"""Random access to atomic_v2 expert actions. One index is one real arm at t."""
import bisect
import json
import os
from pathlib import Path

import h5py
import numpy as np


class AtomicArmDataset:
    def __init__(self, source, labels, horizon):
        self.source = Path(source)
        self.horizon = horizon
        self.rows = []
        self.ends = []
        self._files = {}
        self._pid = None
        labels = Path(labels)
        summary = json.loads((labels / "summary.json").read_text())
        seen = set()
        for task, info in sorted(summary.items()):
            with (labels / f"{task}.jsonl").open() as stream:
                records = [json.loads(line) for line in stream if line.strip()]
            if info["rejected"] or len(records) != info["source_episodes"] or not records:
                raise ValueError(f"Incomplete annotations: {task}")
            for row in records:
                ids, length = row["arm_ids"], row["action_steps"]
                tag = task, row["episode"]
                if (row["task"] != task or row["source"] != f"{task}/{task}.h5" or tag in seen
                        or not 1 <= len(ids) <= 4 or ids != [f"panda-{i}" for i in range(len(ids))]):
                    raise ValueError(f"Invalid source or arm IDs: {tag}")
                seen.add(tag)
                end = 0
                for phase in row["intervals"]:
                    prompts = phase["instructions"]
                    if (phase["start"] != end or phase["end"] <= end or len(prompts) != len(ids)
                            or any(not p.strip() or "|" in p for p in prompts)):
                        raise ValueError(f"Invalid phase at {tag}, {end}")
                    end = phase["end"]
                if length <= 0 or end != length:
                    raise ValueError(f"Incomplete frame coverage: {tag}")
                self.rows.append(row)
                self.ends.append((self.ends[-1] if self.ends else 0) + length * len(ids))
        if not self.rows or horizon < 1:
            raise ValueError("Nonempty dataset and positive horizon required")

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        return dict(self.__dict__, _files={}, _pid=None)

    def episode(self, row):
        if self._pid != os.getpid():
            self._files = {}
            self._pid = os.getpid()
        name = row["source"]
        if name not in self._files:
            self._files[name] = h5py.File(self.source / name, "r")
        return self._files[name][row["episode"]]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect.bisect_right(self.ends, index)
        row = self.rows[i]
        frame, arm = divmod(index - (self.ends[i - 1] if i else 0), len(row["arm_ids"]))
        phase = next(p for p in row["intervals"] if frame < p["end"])
        ep = self.episode(row)
        multi = len(row["arm_ids"]) > 1
        arm_id = row["arm_ids"][arm]
        joints = ep[f"obs/agent/{arm_id}/qpos" if multi else "obs/agent/qpos"]
        targets = ep[f"actions/{arm_id}" if multi else "actions"]
        length = row["action_steps"]
        if targets.shape != (length, 8) or joints.shape != (length + 1, 9):
            raise ValueError(f"Unexpected control layout: {row['source']} {row['episode']} {arm_id}")
        q = joints[frame]
        # Panda jaw opening in metres, measured as the sum of both finger joints.
        state = np.r_[q[:7], q[7:9].sum()].astype(np.float32)
        chunk = targets[frame:min(length, frame + self.horizon)].astype(np.float32)
        chunk = np.pad(chunk, ((0, self.horizon - len(chunk)), (0, 0)), mode="edge")
        cameras = ep["obs/sensor_data"]
        scene = cameras[("head_camera_global" if multi else "head_camera") + "/rgb"][frame]
        private = cameras[f"head_camera_agent{arm}/rgb"][frame] if multi else np.zeros_like(scene)
        return dict(state=state, actions=chunk, prompt=phase["instructions"][arm],
                    image={"base_0_rgb": scene, "left_wrist_0_rgb": private},
                    image_mask={"base_0_rgb": True, "left_wrist_0_rgb": multi})
