"""Derive per-arm instruction intervals from RoboFactory expert HDF5 commands."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


WAIT = "Wait for the other robots."
TASK_ARMS = {
    "CameraAlignment": 3, "LiftBarrier": 2, "LongPipelineDelivery": 4,
    "PassShoe": 2, "PickMeat": 1, "PlaceFood": 2, "StackCube": 1,
    "StrikeCube": 1, "TakePhoto": 4, "ThreeRobotsStackCube": 3,
    "TwoRobotsStackCube": 2,
}


def annotate(task, actions):
    count, frames, _ = actions.shape
    prompts = np.full((count, frames), WAIT, dtype=object)
    events = []
    motion = np.max(np.abs(np.diff(actions[..., :7], axis=1, prepend=actions[:, :1, :7])), axis=2) > 1e-5
    for arm in actions:
        change = np.diff(arm[:, -1], prepend=1.0)
        opening = change > 1e-4
        closing = change < -1e-4
        opened = np.flatnonzero(opening & ~np.r_[False, opening[:-1]])
        closed = np.flatnonzero(closing & ~np.r_[False, closing[:-1]])
        fully_closed = np.flatnonzero((arm[:, -1] <= -0.95) & np.r_[True, arm[:-1, -1] > -0.95])
        events.append((opened, closed, fully_closed))

    def event(arm, kind):
        values = events[arm][kind]
        if not len(values):
            raise ValueError(f"panda-{arm}: missing {('open', 'close', 'fully closed')[kind]} command")
        return int(values[0])

    def motion_start(arm):
        indices = np.flatnonzero(motion[arm])
        if not len(indices):
            raise ValueError(f"panda-{arm}: no moving joint targets")
        return int(indices[0])

    def put(arm, start, end, prompt):
        if not 0 <= start <= end <= frames:
            raise ValueError(f"panda-{arm}: invalid interval {start}:{end}")
        prompts[arm, start:end] = prompt

    def transfer(arm, pick, carry, release):
        done = event(arm, 2)
        put(arm, motion_start(arm), done + 1, pick)
        opened = event(arm, 0)
        put(arm, done + 1, opened, carry)
        last = opened
        while last + 1 < frames and actions[arm, last + 1, -1] > actions[arm, last, -1] + 1e-4:
            last += 1
        put(arm, opened, last + 1, release)
        moving = np.flatnonzero(motion[arm, last + 1:])
        if len(moving):
            put(arm, last + 1, last + 2 + int(moving[-1]), "Move away from the placement area.")

    if task == "LiftBarrier":
        for i in range(count):
            end = event(i, 2)
            put(i, 0, event(i, 1), "Move to your end of the barrier.")
            put(i, event(i, 1), end + 1, "Grasp your end of the barrier.")
            put(i, end + 1, frames, "Lift your end of the barrier together with the other arm.")
    elif task in ("PickMeat", "StrikeCube"):
        end = event(0, 2)
        pick, follow = {
            "PickMeat": ("Grasp the meat.", "Lift and hold the meat."),
            "StrikeCube": ("Grasp the hammer.", "Lift the hammer and strike the cube."),
        }[task]
        put(0, 0, end + 1, pick)
        put(0, end + 1, frames, follow)
    elif task == "PlaceFood":
        transfer(0, "Grasp the meat.", "Carry the meat into the pot.", "Release the meat into the pot.")
        end = event(1, 2)
        put(1, 0, end + 1, "Grasp the lid handle.")
        put(1, end + 1, frames, "Lift the lid and hold it clear of the pot.")
    elif task in ("StackCube", "TwoRobotsStackCube", "ThreeRobotsStackCube"):
        for i in range(count):
            cube = ("cube" if count == 1 else f"cube {chr(65 + i)}")
            target = "the target marker" if i == 0 else f"cube {chr(64 + i)}"
            transfer(i, f"Grasp {cube}.", f"Lift and position {cube} over {target}.",
                     f"Release {cube} onto {target}.")
    elif task in ("PassShoe", "LongPipelineDelivery"):
        order = [0, 1] if task == "PassShoe" else [3, 2, 1, 0]
        for i in order:
            target = "the target marker" if i == order[-1] else "the next arm's pickup area"
            transfer(i, "Pick up the shoe.", f"Carry the shoe to {target}.",
                     f"Set the shoe down at {target}.")
    elif task in ("CameraAlignment", "TakePhoto"):
        meat = event(2, 2)
        for i in (0, 1):
            put(i, 0, meat + 1, "Move to your side of the camera and support it.")
            put(i, meat + 1, frames, "Lift and hold your side of the camera facing the meat.")
        put(2, 0, meat + 1, "Grasp the meat.")
        put(2, meat + 1, frames, "Lift and hold the meat in front of the camera.")
        if task == "TakePhoto":
            put(3, min(motion_start(3), event(3, 1)), frames, "Move to the camera and press the shutter.")

    boundaries = np.r_[0, np.flatnonzero(np.any(prompts[:, 1:] != prompts[:, :-1], axis=0)) + 1, frames]
    return [
        {"start": int(a), "end": int(b), "instructions": prompts[:, a].tolist()}
        for a, b in zip(boundaries[:-1], boundaries[1:])
    ]


def run(source, output):
    output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for task, arms in TASK_ARMS.items():
        name = f"{task}/{task}.h5"
        written = frames = 0
        rejected = {}
        with h5py.File(source / name, "r") as data, (output / f"{task}.jsonl").open("w") as target:
            for key in sorted(data, key=lambda key: int(key.split("_")[-1])):
                group = data[key]["actions"]
                try:
                    if isinstance(group, h5py.Dataset):
                        actions = group[:][None, ...]
                    else:
                        if set(group) != {f"panda-{i}" for i in range(arms)}:
                            raise ValueError("unexpected arm IDs")
                        actions = np.stack([group[f"panda-{i}"][:] for i in range(arms)])
                    if (actions.ndim != 3 or actions.shape[0] != arms or not actions.shape[1]
                            or actions.shape[2] != 8 or not np.isfinite(actions).all()):
                        raise ValueError(f"unexpected actions {actions.shape}")
                    intervals = annotate(task, actions)
                except ValueError as exc:
                    rejected[key] = str(exc)
                    continue
                length = actions.shape[1]
                target.write(json.dumps(dict(task=task, episode=key, source=name, action_steps=length,
                                             arm_ids=[f"panda-{i}" for i in range(arms)],
                                             intervals=intervals)) + "\n")
                written += 1
                frames += length
            summary[task] = dict(source_episodes=len(data), annotated=written, action_steps=frames, rejected=rejected)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for task, row in summary.items():
        print(f"{task}: {row['annotated']}/{row['source_episodes']} episodes", flush=True)
    return all(not row["rejected"] for row in summary.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.source, args.output) else 1)
