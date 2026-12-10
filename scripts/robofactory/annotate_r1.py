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


def annotate(task, actions, commanded):
    """commanded[i,t] compares the joint target with the measured pre-action joints."""
    arms, frames, _ = actions.shape
    if arms != TASK_ARMS[task] or commanded.shape != (arms, frames):
        raise ValueError("Mismatched arm or time axis")
    prompts = np.full((arms, frames), WAIT, dtype=object)
    edges = np.diff(actions[:, :, 7], axis=1, prepend=np.ones((arms, 1)))

    def ramp(i, closing):
        changing = edges[i] < -1e-4 if closing else edges[i] > 1e-4
        indices = np.flatnonzero(changing)
        if not len(indices) or not np.all(np.diff(indices) == 1):
            raise ValueError(f"panda-{i}: expected one continuous gripper ramp")
        return int(indices[0]), int(indices[-1]) + 1

    def paths(i, start, end, expected):
        # follow_path starts at measured q(t); subsequent targets differ.
        # Inactive arms and open/close commands copy q(t) on every step.
        mask = commanded[i, start:end]
        changes = np.diff(np.r_[False, mask, False].astype(int))
        runs = list(zip(start + np.flatnonzero(changes == 1) - 1,
                        start + np.flatnonzero(changes == -1)))
        if len(runs) != expected or any(a < start for a, _ in runs):
            raise ValueError(f"panda-{i} [{start},{end}): expected {expected} paths, got {runs}")
        return runs

    def label(i, start, end, instruction):
        if not 0 <= start < end <= frames:
            raise ValueError(f"panda-{i}: invalid interval {start}:{end}")
        prompts[i, start:end] = instruction

    if task in ("PassShoe", "LongPipelineDelivery"):
        order = [0, 1] if task == "PassShoe" else [3, 2, 1, 0]
        for i in order:
            close, grasped = ramp(i, True)
            opened, released = ramp(i, False)
            approach = paths(i, 0, close, 2)[0][0]
            label(i, approach, grasped, "Pick up the shoe.")
            target = "the target marker" if i == order[-1] else "the next arm's pickup area"
            label(i, grasped, released, f"Place the shoe at {target}.")
            if task == "LongPipelineDelivery" or i == 0:
                start, end = paths(i, released, frames, 1)[0]
                label(i, start, end, "Recover.")
    elif task in ("TwoRobotsStackCube", "ThreeRobotsStackCube"):
        for i in range(arms):
            cube = ("the blue cube", "the green cube", "the red cube")[i]
            target = ("the target marker", "the blue cube", "the green cube")[i]
            _, grasped = ramp(i, True)
            opened, released = ramp(i, False)
            lift, place = paths(i, grasped, opened, 2)
            label(i, 0, grasped, f"Grasp {cube}.")
            label(i, lift[0], lift[1], f"Lift {cube}.")
            if place[0] > lift[1]:
                label(i, lift[1], place[0], f"Hold {cube}.")
            label(i, place[0], released, f"Place {cube} on {target}.")
            if i < arms - 1:
                start, end = paths(i, released, frames, 1)[0]
                label(i, start, end, "Recover.")
    elif task == "StackCube":
        _, grasped = ramp(0, True)
        _, released = ramp(0, False)
        label(0, 0, grasped, "Pick up the blue cube.")
        label(0, grasped, released, "Place the blue cube on the magenta cube.")
    elif task == "LiftBarrier":
        for i in range(arms):
            close, grasped = ramp(i, True)
            start, end = paths(i, grasped, frames, 1)[0]
            label(i, 0, close, "Move to your end of the barrier.")
            label(i, close, grasped, "Grasp your end of the barrier.")
            label(i, start, end, "Lift your end of the barrier.")
            label(i, end, frames, "Hold your end of the barrier up.")
    elif task == "PickMeat":
        _, grasped = ramp(0, True)
        label(0, 0, grasped, "Grasp the meat.")
        label(0, grasped, frames, "Lift the meat.")
    elif task == "StrikeCube":
        _, grasped = ramp(0, True)
        lift, approach, strike = paths(0, grasped, frames, 3)
        label(0, 0, grasped, "Grasp the hammer.")
        label(0, lift[0], lift[1], "Lift the hammer.")
        label(0, approach[0], approach[1], "Position the hammer above the cube.")
        label(0, strike[0], strike[1], "Strike the cube with the hammer.")
        label(0, strike[1], frames, "Hold the hammer.")
    elif task == "PlaceFood":
        _, meat = ramp(0, True)
        opened, released = ramp(0, False)
        _, lid = ramp(1, True)
        lift, place = paths(0, meat, opened, 2)
        lid_start, lid_end = paths(1, lid, frames, 1)[0]
        label(0, 0, meat, "Grasp the meat.")
        label(0, lift[0], lift[1], "Lift the meat.")
        label(0, place[0], released, "Place the meat in the pot.")
        label(0, released, frames, "Keep the gripper open.")
        label(1, 0, lid, "Grab the lid handle.")
        label(1, lid_start, lid_end, "Lift the lid.")
        label(1, lid_end, frames, "Hold the lid open.")
    elif task in ("CameraAlignment", "TakePhoto"):
        _, grasped = ramp(2, True)
        for i in (0, 1):
            _, ready = paths(i, 0, grasped, 1)[0]
            start, end = paths(i, grasped, frames, 1)[0]
            label(i, 0, ready, "Move to your side of the camera.")
            label(i, ready, start, "Hold position at your side of the camera.")
            label(i, start, end, "Lift your side of the camera.")
            if end < frames:
                label(i, end, frames, "Hold your side of the camera.")
        start, end = paths(2, grasped, frames, 1)[0]
        label(2, 0, grasped, "Grasp the meat.")
        label(2, start, end, "Lift the meat." if task == "CameraAlignment"
              else "Position the meat in front of the camera.")
        if task == "TakePhoto":
            label(2, end, frames, "Hold the meat.")
            close, closed = ramp(3, True)
            approach, press = paths(3, closed, frames, 2)
            label(3, close, closed, "Close the gripper.")
            label(3, approach[0], approach[1], "Move to the camera shutter.")
            label(3, press[0], press[1], "Press the camera shutter.")

    boundaries = np.r_[0, np.flatnonzero(np.any(prompts[:, 1:] != prompts[:, :-1], axis=0)) + 1, frames]
    intervals = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        instructions = prompts[:, start].tolist()
        intervals.append(dict(start=int(start), end=int(end), instructions=instructions,
                              prompt=" | ".join(instructions)))
    return intervals


def read_command_mask(trajectory, actions):
    agent = trajectory["obs/agent"]
    qpos = [agent["qpos"]] if actions.shape[0] == 1 else [
        agent[f"panda-{i}/qpos"] for i in range(actions.shape[0])]
    mask = []
    for i, q in enumerate(qpos):
        if q.shape != (actions.shape[1] + 1, 9):
            raise ValueError(f"panda-{i}: unexpected qpos dimensions {q.shape}")
        measured = q[:-1, :7]
        if not np.isfinite(measured).all():
            raise ValueError(f"panda-{i}: non-finite joint state")
        mask.append(np.max(np.abs(actions[i, :, :7] - measured), axis=1) > 1e-6)
    return np.stack(mask)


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
                    intervals = annotate(task, actions, read_command_mask(data[key], actions))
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
