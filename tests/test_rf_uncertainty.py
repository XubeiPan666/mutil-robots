import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from r1_gpt6.robofactory import hybrid, r1
from r1_gpt6.robofactory.uncertainty import draw_ids, gate


class Arm:
    q = np.zeros(9)
    measured = np.eye(4)

    def fk(self, joints):
        mat = np.eye(4)
        mat[:3, 3] = joints[:3]
        mat[:3, :3] = Rotation.from_rotvec(joints[3:6]).as_matrix()
        return mat


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_gate(n):
    samples = np.zeros((3, 50, n, 8))
    arms = [Arm()] * n
    samples[..., 7] = 1
    samples[:, :, -1, 0] = np.array([0., .015, .01])[:, None]
    check = lambda limit=4000: gate(samples, arms, [1.] * n, limit)
    assert check()["draw"] == 2
    assert check()["skip_steps"] == 50 and check(3)["skip_steps"] == 3
    samples[:, 19:, -1, 7] = -1
    assert check()["skip_steps"] == 19
    samples[0, 9, -1, 7] = -1
    assert check()["reason"] == "gripper"
    samples[0, 9, -1, 7] = 1
    samples[1, 0, -1, 5] = .21
    assert check()["reason"] == "dispersion"
    samples[1, 0, -1, 5] = 0
    samples[2, 3, -1, 0] = .04
    assert check()["skip_steps"] == 0
    samples[2, 3, -1, 0] = np.nan
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("joint", [True, False])
def test_schedule_and_counters(joint, monkeypatch, tmp_path):
    name = "panda-0"
    options = hybrid.choices("PickMeat")[name]
    names = [name]
    ops = []

    class Planner:
        rpc = SimpleNamespace(total={}, limits={})

        def review_content(self, text, images, schema):
            req = json.loads(text)
            ops.append(req["operation"])
            return {name: options[0], "request_id": req["request_id"]}

    ctrl = hybrid.Hybrid("PickMeat", Planner(), names, SimpleNamespace(planner=names), names,
                         .05, 4000, dynamic=True, joint=joint)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: Arm())

    def review(chunk, after_switch):
        ops.append("REVIEW")
        ctrl.calls += 1
        ctrl.previous = dict(instructions=ctrl.prompts, review=dict(steps=1, arms={name: dict(mode="student")}))
        ctrl.corrections = {"stale": None}
        return chunk[:1]

    monkeypatch.setattr(ctrl, "review", review)
    samples = np.zeros((3, 50, 1, 8))
    samples[..., 7] = -1
    for i in range(4):
        folder = tmp_path / str(i)
        folder.mkdir()
        ctrl.plan(folder, {"sensor_data": {}}, i, i)
        _, selected = ctrl.screen(samples)
        ctrl.record(selected, dict(issued_grippers=selected[:, :, 7].tolist()))
        if i in (1, 2):
            assert not ctrl.corrections and ctrl.previous["review"] is None
            assert not (folder / "review.json").exists()
    assert ops.count("PLAN") == (1 if joint else 4)
    assert ops.count("REVIEW") == ctrl.metrics(4)["gpt_reviews"] == 2
    assert ctrl.local_steps == 100 and ctrl.skips == 2
    ctrl.screen(samples, after_switch=True)
    assert json.loads((folder / "switched_gate.json").read_text())["reason"] == "new_skill"


def test_independent_noise():
    assert draw_ids(5)[0] == 5
    assert len({tuple(np.random.default_rng([1000, d, arm]).bytes(8))
                for i in range(2) for d in draw_ids(i) for arm in range(4)}) == 24


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_infer_transport(n):
    args = SimpleNamespace(seed=1000, r1_port=1234)
    prompts = ["Wait."] * n
    cameras = np.zeros((1 if n == 1 else n+1, 240, 320, 3), dtype=np.uint8)
    state = np.zeros((n, 8))
    seen = []

    def post(url, data, timeout):
        with np.load(io.BytesIO(data), allow_pickle=False) as payload:
            seen.append(int(payload["decision"]))
            assert list(payload["prompts"]) == prompts and int(payload["seed"]) == 1000
            assert payload["cameras"].shape == cameras.shape
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: dict(actions=np.ones((50, n, 8)), checkpoint="29999"))

    for draw in draw_ids(2):
        chunk, path = r1.infer(SimpleNamespace(post=post), args, state, cameras, prompts, draw)
        assert chunk.shape == (50, n, 8) and path == "29999"
    assert seen == draw_ids(2)
