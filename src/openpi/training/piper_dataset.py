"""Piper LeRobot v2.1, indexed by valid (frame, physical arm) in atomic_v2."""

import functools
import itertools
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


def decode_rgb(path, frame, fps):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        if stream.average_rate != fps:
            raise ValueError(f"Unexpected FPS in {path}")
        container.seek(int(frame / fps / stream.time_base), stream=stream, backward=True)
        for image in container.decode(video=0):
            if image.time is None or image.is_corrupt:
                raise ValueError(f"Invalid frame in {path}")
            if abs(image.time * fps - frame) < 0.02:
                return image.to_ndarray(format="rgb24")
            if image.time * fps > frame:
                break
    raise ValueError(f"Missing exact RGB frame {frame} in {path}")


class PiperDataset:
    def __init__(self, root, horizon=50, split="train"):
        if split not in ("train", "validation") or horizon < 1:
            raise ValueError("Expected train or validation and a positive horizon")
        self.root = Path(root)
        self.horizon = horizon
        self.info = json.loads((self.root / "meta/info.json").read_text())
        base = self.root / "atomic_v2"
        self.prompts = {i: text for text, i in json.loads((base / "vocabulary.json").read_text()).items()}
        with np.load(base / "frames.npz", allow_pickle=False) as data:
            self.offsets = data["offsets"]
            self.codes = data["instruction_id"]
            self.episodes = data["episode_index"]
            mask = data["supervision_mask"]
            train = data["is_train"]
            usable = data["usable"]
        n = self.info["total_frames"]
        if (
            self.info["robot_type"] != "dual_piper"
            or self.codes.shape != (n, 2)
            or mask.shape != self.codes.shape
            or self.offsets[0] != 0
            or self.offsets[-1] != n
            or len(self.offsets) != self.info["total_episodes"] + 1
            or np.any(np.diff(self.offsets) <= 0)
            or not np.array_equal(self.episodes, np.repeat(np.arange(len(self.offsets) - 1), np.diff(self.offsets)))
            or not np.isin(self.codes, list(self.prompts)).all()
            or mask[~usable].any()
        ):
            raise ValueError("Inconsistent atomic_v2 frame index")
        splits = json.loads((base / "splits.json").read_text())
        self.selected = splits[split]
        if sorted(splits["train"] + splits["validation"]) != list(
            range(self.info["total_episodes"])
        ) or not np.array_equal(train, np.isin(self.episodes, splits["train"])):
            raise ValueError("Inconsistent atomic_v2 splits")
        valid = mask & (train[:, None] == (split == "train"))
        self.indices = np.argwhere(valid)
        # Never join two disjoint runs, even if their instructions match again.
        self.lengths = np.zeros_like(mask, dtype=np.int32)
        for arm in range(2):
            cuts = np.flatnonzero(
                np.r_[
                    True,
                    (self.episodes[1:] != self.episodes[:-1])
                    | (self.codes[1:, arm] != self.codes[:-1, arm])
                    | (valid[1:, arm] != valid[:-1, arm]),
                    True,
                ]
            )
            for start, end in itertools.pairwise(cuts):
                if valid[start, arm]:
                    self.lengths[start:end, arm] = np.minimum(horizon, np.arange(end - start, 0, -1))

    def __len__(self):
        return len(self.indices)

    def path(self, episode, camera=None):
        template = self.info["video_path" if camera else "data_path"]
        return self.root / template.format(
            episode_index=episode,
            episode_chunk=episode // self.info["chunks_size"],
            video_key=f"observation.images.{camera}",
        )

    def controls(self, episode):
        start, end = self.offsets[episode : episode + 2]
        return self._read_controls(self.path(episode), episode, start, end)

    @staticmethod
    @functools.lru_cache(maxsize=16)
    def _read_controls(path, episode, start, end):
        table = pq.read_table(path, use_threads=False)
        if (
            not np.array_equal(table["index"].to_numpy(), np.arange(start, end))
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(end - start))
            or not (table["episode_index"].to_numpy() == episode).all()
        ):
            raise ValueError(f"Parquet index mismatch at episode {episode}")
        arrays = []
        for key in ("observation.state", "action"):
            values = table[key].combine_chunks().values.to_numpy().reshape(end - start, 2, 7).astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {key} in episode {episode}")
            arrays.append(values)
        return tuple(arrays)

    def __getitem__(self, index):
        g, arm = self.indices[index]
        ep = int(self.episodes[g])
        t = int(g - self.offsets[ep])
        length = self.lengths[g, arm]
        states, actions = self.controls(ep)
        wrist = ("wrist_left", "wrist_right")[arm]
        images = {
            name: decode_rgb(self.path(ep, cam), t, self.info["fps"])
            for name, cam in (("base_0_rgb", "top"), ("left_wrist_0_rgb", wrist))
        }
        return {
            "image": images,
            "image_mask": dict.fromkeys(images, True),
            "state": states[t, arm].copy(),
            "actions": np.pad(actions[t : t + length, arm], ((0, self.horizon - length), (0, 0)), mode="edge"),
            "action_mask": np.arange(self.horizon) < length,
            "prompt": self.prompts[self.codes[g, arm]],
        }

    def norm_batches(self):
        """Use the same valid action windows as training, without reading images."""
        for ep in self.selected:
            start, end = self.offsets[ep : ep + 2]
            spans = self.lengths[start:end]
            t, arm = np.nonzero(spans)
            if not len(t):
                continue
            q, a = self.controls(ep)
            state = q[t, arm]
            row, step = np.nonzero(np.arange(self.horizon) < spans[t, arm, None])
            targets = a[t[row] + step, arm[row]]
            targets[:, :6] -= state[row, :6]
            yield state, targets
