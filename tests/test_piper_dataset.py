import json

import numpy as np
import pytest

from openpi.training import piper_dataset


@pytest.fixture
def root(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(
        json.dumps(
            {
                "total_frames": 8,
                "total_episodes": 3,
                "robot_type": "dual_piper",
                "fps": 30,
                "chunks_size": 1000,
                "video_path": "{video_key}/{episode_index}.mp4",
            }
        )
    )
    labels = tmp_path / "atomic_v2"
    labels.mkdir()
    (labels / "splits.json").write_text('{"train":[0,1],"validation":[2]}')
    (labels / "vocabulary.json").write_text('{"Pick":0,"Place":1}')
    np.savez(
        labels / "frames.npz",
        offsets=[0, 5, 6, 8],
        episode_index=[0, 0, 0, 0, 0, 1, 2, 2],
        instruction_id=[[0, 0], [0, 1], [0, 1], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1]],
        supervision_mask=np.array([[1, 1], [1, 1], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]], bool),
        is_train=np.arange(8) < 6,
        usable=np.ones(8, bool),
    )
    return tmp_path


def test_arm_windows(root, monkeypatch):
    ds = piper_dataset.PiperDataset(root, horizon=4)
    assert len(ds) == 11
    np.testing.assert_array_equal(ds.lengths, [[2, 1], [1, 4], [0, 3], [1, 2], [1, 1], [1, 1], [0, 0], [0, 0]])
    held_out = piper_dataset.PiperDataset(root, horizon=4, split="validation")
    np.testing.assert_array_equal(held_out.indices, [[6, 0], [6, 1], [7, 0], [7, 1]])
    controls = np.arange(70, dtype=np.float32).reshape(5, 2, 7)
    monkeypatch.setattr(ds, "controls", lambda ep: (controls, controls + 3))
    monkeypatch.setattr(piper_dataset, "decode_rgb", lambda path, t, fps: path.parent.name)
    left, right = ds[0], ds[1]
    assert right["image"]["left_wrist_0_rgb"] == "observation.images.wrist_right"
    assert left["image"]["left_wrist_0_rgb"] == "observation.images.wrist_left"
    np.testing.assert_array_equal(left["action_mask"], [1, 1, 0, 0])
    np.testing.assert_array_equal(left["actions"], controls[[0, 1, 1, 1], 0] + 3)
    np.testing.assert_array_equal(right["state"], controls[0, 1])
    states, actions = next(ds.norm_batches())
    assert len(states) == 9
    assert len(actions) == 16
    np.testing.assert_array_equal(actions[1, :6], 17)
    assert actions[1, 6] == controls[1, 0, 6] + 3


def test_reject_split_leak(root):
    (root / "atomic_v2/splits.json").write_text('{"train":[0,1,2],"validation":[2]}')
    with pytest.raises(ValueError, match="splits"):
        piper_dataset.PiperDataset(root)
