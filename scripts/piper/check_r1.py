"""One real three-task gradient probe. No optimizer step, W&B or checkpoint writes."""

import json

import av
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyarrow.parquet as pq

from openpi import transforms
from openpi.models import model
from openpi.models import tokenizer
from openpi.training import config
from openpi.training import data_loader
from openpi.training import sharding
from scripts import train


def batch(cfg):
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    ready = data_loader.transform_dataset(raw, dc)
    rows = [json.loads(line) for line in (raw.root / "atomic_v2/episodes.jsonl").read_text().splitlines()]
    tok = tokenizer.PaligemmaTokenizer(cfg.model.max_token_len)
    samples = []
    for ep, t, h in [(141, 175, 1), (213, 170, 1), (405, 540, 0)]:
        row = rows[ep]
        assert row["split"] == "train"
        assert row["task_index"] == len(samples)
        g = raw.offsets[ep] + t
        (idx,) = np.flatnonzero((raw.indices == [g, h]).all(axis=1))
        sample = raw[idx]
        phase = next(x for x in row["intervals"] if x["start"] <= t < x["end"])
        assert sample["prompt"] == phase["instructions"][h]
        assert phase["supervision_mask"][h]
        stop = next(
            (
                x["start"]
                for x in row["intervals"]
                if x["start"] > t and (not x["supervision_mask"][h] or x["instructions"][h] != sample["prompt"])
            ),
            row["action_steps"],
        )
        valid = np.arange(cfg.model.action_horizon) < stop - t
        np.testing.assert_array_equal(sample["action_mask"], valid)
        table = pq.read_table(raw.root / row["source"])
        cols = slice(7 * h, 7 * h + 7)
        state = np.asarray(table["observation.state"][t].as_py(), np.float32)[cols]
        target = np.asarray(table["action"].slice(t, int(valid.sum())).to_pylist(), np.float32)[:, cols]
        np.testing.assert_array_equal(sample["state"], state)
        np.testing.assert_array_equal(sample["actions"][valid], target)
        wrist = ("wrist_left", "wrist_right")[h]
        for key, camera in (("base_0_rgb", "top"), ("left_wrist_0_rgb", wrist)):
            # Decode from frame zero, independently of the random seek implementation.
            path = raw.root / f"videos/chunk-000/observation.images.{camera}/episode_{ep:06d}.mp4"
            with av.open(str(path)) as stream:
                rgb = next(x for j, x in enumerate(stream.decode(video=0)) if j == t).to_ndarray(format="rgb24")
            np.testing.assert_array_equal(sample["image"][key], rgb)
        target[:, :6] -= state[:6]
        expected = transforms.Normalize(dc.norm_stats, use_quantiles=True)({"state": state, "actions": target})
        y = ready[idx]
        np.testing.assert_allclose(y["actions"][valid, :7], expected["actions"], atol=1e-5)
        np.testing.assert_array_equal(y["actions"][:, 7:], 0)
        np.testing.assert_allclose(y["state"], np.pad(expected["state"], (0, 25)))
        tokens, mask = tok.tokenize(sample["prompt"], y["state"])
        np.testing.assert_array_equal(y["tokenized_prompt"], tokens)
        np.testing.assert_array_equal(y["tokenized_prompt_mask"], mask)
        np.testing.assert_array_equal(y["action_mask"], valid)
        samples.append(y)
        print(row["task"], ep, t, wrist, sample["prompt"], "valid", valid.sum(), flush=True)
    return data_loader._collate_fn(samples)  # noqa: SLF001 - use the training loader's exact collation


def main():
    cfg = config.get_config("pi05_piper_r1_atomic_v2")
    data = batch(cfg)
    obs = model.Observation.from_dict(data)
    actions = jnp.asarray(data["actions"])
    print("devices", jax.devices(), "loading", cfg.weight_loader.params_path, flush=True)
    state, _ = train.init_train_state(cfg, jax.random.key(0), sharding.make_mesh(1), resume=False)
    network = nnx.merge(state.model_def, state.params)
    network.train()

    @nnx.jit
    def check(net, inputs, targets):
        def objective(policy):
            losses = policy.compute_loss(jax.random.key(42), inputs, targets, train=True)
            return losses.mean(), losses

        (loss, losses), grads = nnx.value_and_grad(
            objective, argnums=nnx.DiffState(0, cfg.trainable_filter), has_aux=True
        )(net)
        return loss, losses, optax.global_norm(grads)

    loss, losses, norm = check(network, obs, actions)
    assert np.isfinite(losses).all()
    assert np.isfinite(norm)
    assert float(norm) > 0
    np.testing.assert_array_equal(np.asarray(losses)[~data["action_mask"]], 0)
    assert int(state.step) == 0
    print(
        "per task", np.asarray(losses).mean(1), "mean", float(loss), "grad_norm", float(norm), "step", int(state.step)
    )


if __name__ == "__main__":
    main()
