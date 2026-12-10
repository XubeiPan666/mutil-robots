"""CPU integration probe: real phase edges and one mixed R1 gradient evaluation."""
import argparse
import dataclasses
from pathlib import Path
from unittest.mock import patch

import flax.nnx as nnx
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi import transforms
from openpi.models import gemma, model, siglip, tokenizer
from openpi.training import config, data_loader


def real_batch(cfg):
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    ready = data_loader.transform_dataset(raw, dc)
    tok = tokenizer.PaligemmaTokenizer(cfg.model.max_token_len)
    normalize = transforms.Normalize(dc.norm_stats, use_quantiles=True)
    seen, batch = set(), []
    for i, row in enumerate(raw.rows):
        if row["task"] in seen:
            continue
        seen.add(row["task"])
        n, ids = row["action_steps"], row["arm_ids"]
        boundary = row["intervals"][1]["start"]
        with h5py.File(raw.source / row["source"]) as f:
            ep = f[row["episode"]]
            for t in sorted({boundary - 1, boundary, n - 1}):
                for a, arm in enumerate(ids):
                    idx = (raw.ends[i - 1] if i else 0) + t * len(ids) + a
                    x = raw[idx]
                    single = len(ids) == 1
                    q = ep["obs/agent/qpos" if single else f"obs/agent/{arm}/qpos"][t]
                    state = np.r_[q[:7], q[7] + q[8]].astype(np.float32)
                    act = ep["actions" if single else f"actions/{arm}"][:]
                    expected = act[np.minimum(t + np.arange(cfg.model.action_horizon), n - 1)].astype(np.float32)
                    prompt = next(p["instructions"][a] for p in row["intervals"] if p["start"] <= t < p["end"])
                    assert x["prompt"] == prompt
                    np.testing.assert_allclose(x["state"], state)
                    np.testing.assert_array_equal(x["actions"], expected)
                    cams = ep["obs/sensor_data"]
                    scene = cams["head_camera/rgb" if single else "head_camera_global/rgb"][t]
                    private = np.zeros_like(scene) if single else cams[f"head_camera_agent{a}/rgb"][t]
                    np.testing.assert_array_equal(x["image"]["base_0_rgb"], scene)
                    np.testing.assert_array_equal(x["image"]["left_wrist_0_rgb"], private)
                    assert x["image_mask"] == {"base_0_rgb": True, "left_wrist_0_rgb": not single}
                    expected[:, :7] -= state[None, :7]
                    norm = normalize(dict(state=state, actions=expected))
                    y = ready[idx]
                    unpadded = slice(0, 8)
                    np.testing.assert_allclose(y["actions"][:, unpadded], norm["actions"], atol=1e-5)
                    np.testing.assert_array_equal(y["actions"][:, 8:], 0)
                    padded = np.pad(norm["state"], (0, 24))
                    np.testing.assert_allclose(y["state"], padded)
                    tokens, mask = tok.tokenize(prompt, padded)
                    np.testing.assert_array_equal(y["tokenized_prompt"], tokens)
                    np.testing.assert_array_equal(y["tokenized_prompt_mask"], mask)
                    if t == boundary:
                        batch.append(y)
        print(f"aligned {row['task']} {row['episode']} arms={len(ids)} boundary={boundary} tail={n-1}", flush=True)
    assert len(seen) == 11 and len(batch) == 25
    return data_loader._collate_fn(batch)


def full_checkpoint_check(cfg, checkpoint, obs, actions):
    params = model.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
    net = cfg.model.load(params, remove_extra_params=False)
    net.train()
    # Equal-weight gradient over all 25 arms, one microbatch at a time on CPU.
    @nnx.jit
    def gradient(m, key, o, targets):
        def objective(policy):
            return policy.compute_loss(key, o, targets, train=True).mean()
        return nnx.value_and_grad(objective, argnums=nnx.DiffState(0, cfg.trainable_filter))(m)

    @jax.jit
    def add(total, grad):
        return jax.tree.map(jnp.add, total, grad)

    total, losses = None, []
    for i in range(len(actions)):
        key = jax.random.fold_in(jax.random.key(42), i)
        loss, grad = gradient(net, key, jax.tree.map(lambda x: x[i:i + 1], obs), actions[i:i + 1])
        loss = float(loss)
        total = grad if total is None else add(total, grad)
        losses.append(loss)
        print(f"full R1 arm {i + 1}/{len(actions)} loss={loss:.6g}", flush=True)
    norm = float(optax.global_norm(total)) / len(actions)
    if not np.isfinite(losses).all() or not np.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid full R1 loss/gradient")
    print(f"full R1 CPU mixed loss={np.mean(losses):.8g} grad_norm={norm:.8g}", flush=True)


def main(checkpoint=None):
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run this probe with JAX_PLATFORMS=cpu")
    cfg = config.get_config("pi05_robofactory_r1_atomic_v2")
    data = real_batch(cfg)
    obs = model.Observation.from_dict(data)
    actions = jnp.asarray(data["actions"])
    if checkpoint is not None:
        full_checkpoint_check(cfg, checkpoint, obs, actions)
        return
    # Same trainable LoRA paths and computations; shrink only the test backbone.
    get_gemma, vision = gemma.get_config, siglip.Module

    def small_gemma(name):
        return dataclasses.replace(get_gemma("dummy"), depth=2, lora_configs=get_gemma(name).lora_configs)

    def small_vision(**kwargs):
        return vision(**{**kwargs, "variant": None, "width": 64, "depth": 2, "mlp_dim": 128,
                         "num_heads": 4, "patch_size": (32, 32)})

    with patch.object(gemma, "get_config", small_gemma), patch.object(siglip, "Module", small_vision):
        network = cfg.model.create(jax.random.key(1))
        network.train()

        @nnx.jit
        def step(net, observations, targets):
            def objective(m):
                return m.compute_loss(jax.random.key(42), observations, targets, train=True).mean()
            loss, grad = nnx.value_and_grad(objective, argnums=nnx.DiffState(0, cfg.trainable_filter))(net)
            return loss, optax.global_norm(grad)

        loss, norm = map(float, step(network, obs, actions))
        if not np.isfinite([loss, norm]).all() or norm <= 0:
            raise RuntimeError(f"Invalid loss/gradient: {loss}, {norm}")
        print(f"CPU mixed forward/backward arms={actions.shape[0]} targets={actions.shape} loss={loss} grad_norm={norm}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Use full R1 weights and accumulate all real-arm gradients")
    main(parser.parse_args().checkpoint)
