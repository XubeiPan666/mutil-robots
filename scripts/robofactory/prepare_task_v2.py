"""Materialize A1 labels in a new directory, keeping the V2 sampling index intact."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from openpi.training.robofactory_dataset import AtomicArmDataset
from r1_gpt6.robofactory.tasks import TASKS


def task_row(original):
    row = copy.deepcopy(original)
    arms, goal = TASKS[row["task"]]
    if len(row["arm_ids"]) != arms or not goal.strip() or "|" in goal:
        raise ValueError(f"Invalid goal or arm count for {row['task']}")
    for phase in row["intervals"]:
        phase["instructions"] = [goal] * arms
        phase["prompt"] = " | ".join(phase["instructions"])
    return row


def digest(directory):
    result = hashlib.sha256()
    for name in ["summary.json"] + [task + ".jsonl" for task in sorted(TASKS)]:
        result.update(name.encode())
        result.update((directory / name).read_bytes())
    return result.hexdigest()


def check_samples(old, new):
    # Include phase transitions, all arms, and terminal padding on three demos/task.
    checked = 0
    for end, row in zip(old.ends, old.rows):
        if row["episode"] not in {"traj_0", "traj_74", "traj_149"}:
            continue
        count, goal = TASKS[row["task"]]
        start = end - count * row["action_steps"]
        frames = {0, row["action_steps"] - 1}
        for phase in row["intervals"][1:]:
            frames.update([phase["start"] - 1, phase["start"]])
        for frame in sorted(frames):
            for arm in range(count):
                index = start + frame * count + arm
                a, b = old[index], new[index]
                if b["prompt"] != goal or a["image_mask"] != b["image_mask"]:
                    raise ValueError(f"Prompt or mask mismatch at {index}")
                for key in ("state", "actions"):
                    np.testing.assert_array_equal(a[key], b[key])
                for camera in a["image"]:
                    np.testing.assert_array_equal(a["image"][camera], b["image"][camera])
                checked += 1
    if not checked:
        raise ValueError("No real samples checked")
    return checked


def prepare(source, output, data=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    summary = json.loads((source / "summary.json").read_text())
    if set(summary) != set(TASKS) or any(info["source_episodes"] != 150 for info in summary.values()):
        raise ValueError("Expected the full 11-task, 150-demonstration V2 dataset")
    old = AtomicArmDataset(data or ".", source, 50)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "labels"
        stage.mkdir()
        (stage / "summary.json").write_bytes((source / "summary.json").read_bytes())
        for task in sorted(TASKS):
            with (stage / f"{task}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for row in old.rows:
                    if row["task"] == task:
                        stream.write(json.dumps(task_row(row)) + "\n")
        new = AtomicArmDataset(data or ".", stage, 50)
        if old.ends != new.ends or len(new) != 1236223:
            raise ValueError("V2 sample offsets changed")
        for a, b in zip(old.rows, new.rows):
            if task_row(a) != b:
                raise ValueError(f"Label mismatch in {a['task']} {a['episode']}")
        report = dict(
            tasks=len(summary), demonstrations=len(new.rows), samples=len(new),
            intervals=sum(len(row["intervals"]) for row in new.rows),
            real_samples=check_samples(old, new) if data is not None else 0,
            source_sha256=digest(source), output_sha256=digest(stage),
        )
        (stage / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, help="Compare real HDF5 observations and actions on the training host")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.data), indent=2))
