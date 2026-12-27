"""Calculate train-only statistics using valid targets of the Piper R1 flow."""

from pathlib import Path

import numpy as np

from openpi.shared import normalize
from openpi.training import config
from openpi.training.piper_dataset import PiperDataset


def statistics(batches):
    x = np.concatenate(batches, axis=0)
    low, high = np.quantile(x, [0.01, 0.99], axis=0)
    if not np.isfinite(x).all() or np.any(low >= high):
        raise ValueError("Invalid or degenerate Piper quantiles")
    return normalize.NormStats(mean=x.mean(0, dtype=np.float64), std=x.std(0, dtype=np.float64), q01=low, q99=high)


def main():
    cfg = config.get_config("pi05_piper_r1_atomic_v2")
    dataset = PiperDataset(cfg.data.repo_id, cfg.model.action_horizon, split="train")
    states, targets = zip(*dataset.norm_batches(), strict=True)
    assert sum(map(len, states)) == len(dataset)
    output = Path(cfg.data.assets.assets_dir) / cfg.data.assets.asset_id
    normalize.save(output, {"state": statistics(states), "actions": statistics(targets)})
    print(f"train arm starts={len(dataset)}, valid targets={sum(map(len, targets))}, output={output}")


if __name__ == "__main__":
    main()
