"""Single-device RoboFactory V3 training and short preflight, using scripts.train."""
import argparse
from collections import Counter
import dataclasses
import json
import os
from pathlib import Path

import jax
import numpy as np

from openpi.policies.robofactory_policy import SKILLS, skill_id
from openpi.training import config, data_loader
from scripts import train
from scripts.robofactory.annotate_r1 import TASK_ARMS
from scripts.robofactory.build_plan import compile_plan

CONFIG = "pi05_robofactory_r1_skill_lora_atomic_v3"


def check_data(cfg):
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    labels = Path(dc.atomic_annotations)
    if not dc.norm_stats or labels.name != "robofactory_r1_instructions_atomic_v3":
        raise ValueError("Missing normalization or wrong annotation version")
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    if compile_plan(labels) != json.loads((labels / "atomic_plan.json").read_text()):
        raise ValueError("V3 evaluation prompts differ from training annotations")
    by_task = Counter()
    counts = Counter()
    examples = {}
    for i, row in enumerate(raw.rows):
        task, n = row["task"], len(row["arm_ids"])
        if n != TASK_ARMS[task]:
            raise ValueError(f"Wrong number of arms in {task}")
        by_task[task] += 1
        start = raw.ends[i] - n * row["action_steps"]
        for phase in row["intervals"]:
            for arm, prompt in enumerate(phase["instructions"]):
                counts[SKILLS[skill_id(prompt)]] += phase["end"] - phase["start"]
                examples.setdefault(prompt, start + n * phase["start"] + arm)
    if (by_task != Counter(dict.fromkeys(TASK_ARMS, 150)) or len(raw) != 1236223
            or sum(counts.values()) != len(raw) or set(counts) != set(SKILLS) or len(examples) != 31):
        raise ValueError(f"Unexpected V3 distribution: {by_task}, {counts}, {len(examples)} prompts")
    print("V3 data", labels, "episodes", len(raw.rows), "skills", dict(counts), flush=True)
    ready = data_loader.transform_dataset(raw, dc)
    for prompt, idx in examples.items():
        sample = ready[idx]
        if (sample["skill_labels"].tolist() != [skill_id(prompt)] or sample["actions"].shape != (50, 32)
                or not np.isfinite(sample["actions"]).all() or not np.isfinite(sample["state"]).all()):
            raise ValueError(f"Bad transformed training sample for {prompt}")
    print("Checked all 31 prompts through the training transforms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--checkpoint-base-dir", type=Path, required=True)
    parser.add_argument("--probe", action="store_true", help="Run 5 steps with the full model and save separately")
    args = parser.parse_args()
    if not args.exp_name or Path(args.exp_name).name != args.exp_name or args.exp_name in (".", ".."):
        parser.error("Use a single experiment name")
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(f"Expected one visible GPU, got {devices}")
    cfg = dataclasses.replace(config.get_config(CONFIG), exp_name=args.exp_name,
                              checkpoint_base_dir=str(args.checkpoint_base_dir.resolve()),
                              project_name=os.environ.get("WANDB_PROJECT", "mutil-robots"))
    if args.probe:
        cfg = dataclasses.replace(cfg, num_train_steps=5, log_interval=1, wandb_enabled=False)
    if cfg.checkpoint_dir.exists():
        raise FileExistsError(cfg.checkpoint_dir)
    if Path(cfg.weight_loader.params_path).resolve() != Path(os.environ["FUTURE_PI05_PARAMS"]).resolve():
        raise ValueError("Expected local pi05_base/params")
    print(CONFIG, devices[0].device_kind, os.environ.get("CUDA_VISIBLE_DEVICES"), cfg.checkpoint_dir,
          "steps", cfg.num_train_steps, "seed", cfg.seed, "batch", cfg.batch_size, "fsdp", cfg.fsdp_devices,
          "weights", cfg.weight_loader.params_path, "rank", cfg.model.skill_lora_rank, flush=True)
    check_data(cfg)
    train.main(cfg)
    print("Training complete", cfg.checkpoint_dir, flush=True)


if __name__ == "__main__":
    main()
