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
    joint_speed = np.linalg.norm(np.diff(actions[..., :7], axis=1, prepend=actions[:, :1, :7]), axis=2)
    # Ignore small target updates while another arm is moving or releasing.
    motion = joint_speed > 0.003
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

    def release_end(arm):
        opened = event(arm, 0)
        while opened + 1 < frames and actions[arm, opened + 1, -1] > actions[arm, opened, -1] + 1e-4:
            opened += 1
        return opened + 1

    def place(arm, start, prompt):
        end = release_end(arm)
        put(arm, start, end, prompt)
        moving = np.flatnonzero(motion[arm, end:])
        if len(moving):
            put(arm, end, end + 1 + int(moving[-1]), "Recover.")
        return end

    def pick(arm, prompt, start=0):
        end = event(arm, 2) + 1
        put(arm, start, end, prompt)
        return end

    if task == "LiftBarrier":
        for i in range(count):
            put(i, 0, event(i, 1), "Move to your end of the barrier.")
            end = pick(i, "Grasp your end of the barrier.", event(i, 1))
            put(i, end, frames, "Lift your end of the barrier.")
    elif task == "PickMeat":
        end = pick(0, "Pick up the meat.")
        put(0, end, frames, "Lift the meat.")
    elif task == "StrikeCube":
        end = pick(0, "Pick up the hammer.")
        # TOPP slows at the end of the first post-grasp segment (vertical lift).
        speed = joint_speed[0]
        peaks = np.flatnonzero(speed[end:] > 0.015) + end
        valleys = np.flatnonzero((speed[1:-1] <= speed[:-2]) & (speed[1:-1] < speed[2:])) + 1
        if not len(peaks):
            raise ValueError("missing hammer lift")
        valleys = valleys[(valleys > peaks[0]) & (speed[valleys] < 0.003)]
        if not len(valleys):
            raise ValueError("missing hammer lift endpoint")
        strike = int(valleys[0]) + 1
        put(0, end, strike, "Lift the hammer.")
        put(0, strike, frames, "Strike the cube with the hammer.")
    elif task == "PlaceFood":
        meat = pick(0, "Pick up the meat.")
        place(0, meat, "Place the meat in the pot.")
        lid = pick(1, "Grab the lid handle.")
        moving = np.flatnonzero(motion[1, lid:])
        if not len(moving):
            raise ValueError("missing lid lift")
        hold = lid + int(moving[-1]) + 1
        put(1, lid, hold, "Lift the lid.")
        put(1, hold, frames, "Hold the lid open.")
    elif task == "StackCube":
        end = pick(0, "Pick up the movable cube.")
        place(0, end, "Place the movable cube on the other cube.")
    elif task in ("TwoRobotsStackCube", "ThreeRobotsStackCube"):
        ready = max(event(i, 2) + 1 for i in range(count))
        # The last arm lifts with its peers, then holds while the first arm places.
        first_release = event(0, 0)
        last_move = np.flatnonzero(motion[-1, ready:first_release])
        if not len(last_move):
            raise ValueError("missing shared cube lift")
        lift_end = ready + int(last_move[-1]) + 1
        if first_release - lift_end < 3:
            raise ValueError("missing stationary interval after shared cube lift")
        previous_release = lift_end
        colors = ("blue", "green", "red")
        for i in range(count):
            cube = f"the {colors[i]} cube"
            target = "the target marker" if i == 0 else f"the {colors[i - 1]} cube"
            end = pick(i, f"Pick up {cube}.")
            put(i, end, lift_end, f"Lift {cube}.")
            start = previous_release
            if i:
                # The preceding arm withdraws before this arm starts placement.
                moving = np.flatnonzero(motion[i, start:event(i, 0)])
                if not len(moving):
                    raise ValueError(f"panda-{i}: missing placement motion")
                start += int(moving[0])
                put(i, lift_end, start, f"Hold {cube}.")
            previous_release = place(i, start, f"Place {cube} on {target}.")
    elif task in ("PassShoe", "LongPipelineDelivery"):
        order = [0, 1] if task == "PassShoe" else [3, 2, 1, 0]
        for i in order:
            target = "the target marker" if i == order[-1] else "the next arm's pickup area"
            start = 0 if i == order[0] else min(motion_start(i), event(i, 1))
            end = pick(i, "Pick up the shoe.", start)
            place(i, end, f"Place the shoe at {target}.")
    elif task in ("CameraAlignment", "TakePhoto"):
        meat = pick(2, "Pick up the meat.")
        photo = event(3, 1) if task == "TakePhoto" else frames
        for i in (0, 1):
            put(i, 0, meat, "Move to your side of the camera.")
            put(i, meat, photo, "Lift your side of the camera.")
            put(i, photo, frames, "Hold your side of the camera.")
        put(2, meat, photo, "Position the meat in front of the camera.")
        put(2, photo, frames, "Hold the meat.")
        if task == "TakePhoto":
            shutter = event(3, 2) + 1
            put(3, photo, shutter, "Close the gripper.")
            put(3, shutter, frames, "Press the camera shutter.")

    if any(" and " in instruction.lower() or "together" in instruction.lower()
           for instruction in np.unique(prompts)):
        raise ValueError("Expected one local action per arm")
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
