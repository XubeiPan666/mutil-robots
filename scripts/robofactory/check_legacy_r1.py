"""Emit deterministic legacy ACG-Bench tensors for before/after checkout comparison."""
import argparse
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model
from openpi.training import config, data_loader
from openpi.training.config_utils import without_augmentation
from r1_gpt6.serve import deployment_config


def main(checkpoint, output):
    cfg = without_augmentation(config.get_config("pi05_intent_ar_r1_no_comm_fixed_order"))
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    x = data_loader.transform_dataset(raw, dc)[0]
    batch = data_loader._collate_fn([x])
    obs = model.Observation.from_dict(batch)
    targets = jnp.asarray(batch["actions"])
    assert targets.shape == (1, 50, 64) and obs.state.shape == (1, 64)
    deploy = deployment_config(checkpoint)
    params = model.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
    net = deploy.model.load(params, remove_extra_params=False)
    net.eval()

    @nnx.jit
    def evaluate(m, o, actions):
        key = jax.random.key(42)
        return m.compute_loss(key, o, actions), m.sample_actions(key, o, num_steps=1)

    loss, prediction = map(np.asarray, evaluate(net, obs, targets))
    assert prediction.shape == targets.shape and np.isfinite(prediction).all() and np.isfinite(loss).all()
    np.savez(output, state=obs.state, prompt=obs.tokenized_prompt, prompt_mask=obs.tokenized_prompt_mask,
             targets=targets, loss=loss, prediction=prediction, **{k: np.asarray(v) for k, v in obs.images.items()})
    print(f"legacy checkpoint loaded; prediction={prediction.shape} loss={loss.mean():.6g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.checkpoint, args.output)
