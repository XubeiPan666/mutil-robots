"""Compute eight physical-slot quantiles without decoding camera streams."""
import argparse
from pathlib import Path

import numpy as np

from openpi.shared import normalize
from openpi.training.config import get_config
from openpi.training.robofactory_dataset import AtomicArmDataset


def compute(config):
    horizon = config.model.action_horizon
    dataset = AtomicArmDataset(config.data.repo_id, config.data.base_config.atomic_annotations, horizon)
    state_stats, action_stats = normalize.RunningStats(), normalize.RunningStats()
    for row in dataset.rows:
        ep = dataset.episode(row)
        n = row["action_steps"]
        chunk_indices = np.minimum(np.arange(n)[:, None] + np.arange(horizon), n - 1)
        for arm in row["arm_ids"]:
            multi = len(row["arm_ids"]) > 1
            q = ep[f"obs/agent/{arm}/qpos" if multi else "obs/agent/qpos"][:-1]
            targets = ep[f"actions/{arm}" if multi else "actions"][:]
            if q.shape != (n, 9) or targets.shape != (n, 8):
                raise ValueError(f"Dataset/annotation length mismatch: {row['source']} {row['episode']} {arm}")
            state = np.column_stack([q[:, :7], q[:, 7:9].sum(axis=1)]).astype(np.float32)
            chunks = targets[chunk_indices].astype(np.float32)
            chunks[:, :, :7] -= state[:, None, :7]
            if not np.isfinite(chunks).all() or not np.isfinite(state).all():
                raise ValueError(f"Nonfinite control data: {row['source']} {row['episode']} {arm}")
            state_stats.update(state)
            action_stats.update(chunks)
    return dict(state=state_stats.get_statistics(), actions=action_stats.get_statistics())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = get_config("pi05_robofactory_r1_atomic_v2")
    directory = args.output or Path(cfg.data.assets.assets_dir) / cfg.data.assets.asset_id
    stats = compute(cfg)
    normalize.save(directory, stats)
    print("Wrote shared RoboFactory statistics:", directory, flush=True)
