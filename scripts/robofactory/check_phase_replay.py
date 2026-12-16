"""Offline only. Replay proprioception, then compare switches against training labels."""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

from r1_gpt6.robofactory.phases import CONTROLLERS, PLAN
from r1_gpt6.robofactory.serve_r1 import CONFIG, SKILL_V3


def replay(ep, row, mode="legacy"):
    names = row["arm_ids"]
    multi = len(names) > 1
    joints = np.stack([ep[f"obs/agent/{i}/qpos" if multi else "obs/agent/qpos"][:] for i in names], 1)
    commands = np.stack([ep[f"actions/{i}" if multi else "actions"][:, 7] for i in names], 1)
    states = np.concatenate([joints[:, :, :7], joints[:, :, 7:].sum(-1, keepdims=True)], -1)
    controller = CONTROLLERS[mode](row["task"], states[0])
    changes = []
    for t, grip in enumerate(commands, 1):
        if controller.update(states[t], grip):
            changes.append(t)
    return changes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", choices=CONTROLLERS, default="legacy")
    args = parser.parse_args()
    ws = Path(os.environ["PROJECT_WS"])
    failures = 0
    for task, phases in PLAN.items():
        version = "v3" if CONFIG == SKILL_V3 else "v2"
        source = ws / f"datasets/robofactory_r1_instructions_atomic_{version}" / f"{task}.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        passed = 0
        errors = []
        with h5py.File(ws / "research/per-arm-replanning/robofactory-original/data" / rows[0]["source"]) as data:
            for row in rows:
                observed = replay(data[row["episode"]], row, args.controller)
                if [p["instructions"] for p in row["intervals"]] != [p["prompts"] for p in phases]:
                    raise ValueError(f"Changed prompts in {task}")
                expected = [p["end"] for p in row["intervals"][:-1]]
                passed += len(observed) == len(expected)
                errors.extend(abs(x-y) for x, y in zip(observed, expected))
        failures += len(rows) - passed
        print(task, passed, "/", len(rows), "switch error (steps) p50/p95/max",
              np.percentile(errors, [50, 95, 100]) if errors else "-", flush=True)
    if failures:
        raise SystemExit(f"{failures} demonstrations did not reach the last phase")


if __name__ == "__main__":
    main()
