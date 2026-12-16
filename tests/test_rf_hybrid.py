"""Exercise the live plan/review protocol offline for every RoboFactory arm layout."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.robofactory import batch, hybrid
from r1_gpt6.robofactory.r1 import frames
from r1_gpt6.robofactory.wrist_camera import camera_names
from r1_gpt6.robofactory.tasks import TASKS


@pytest.mark.parametrize("task", TASKS)
def test_dynamic_review(task, tmp_path, monkeypatch):
    n = TASKS[task][0]
    names = [f"panda-{i}" for i in range(n)]
    camera = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: camera))
    views = camera_names(n, True)
    obs = dict(sensor_data={v: {"rgb": [rgb]} for v in views})
    assert len(frames(obs, n)) == len(views) - n
    candidate = np.zeros((50, n, 8), dtype=np.float32)
    candidate[:, :, 0] = np.arange(n)
    pose = dict(position=[0., 0., 0.], quaternion_wxyz=[1., 0., 0., 0.], gripper_closed=False)

    class FakeArm:
        def __init__(self, p, agent):
            self.measured = np.eye(4)
            self.q = np.zeros(9)

        def preview(self, chunk):
            return [pose] * len(chunk)

        def bounded_step(self, target, q):
            return q + .01

    class FakeGPT:
        rpc = SimpleNamespace(total={}, limits={})

        def review_content(self, text, images, schema):
            fields = schema["properties"]
            rid = fields["request_id"]["enum"][0]
            assert set(images) == {"current_" + v for v in views}
            if "arm_behavior" not in fields:
                req = json.loads(text)
                assert req["operation"] == "PLAN" and req["previous"] is None
                assert "phase" not in req and "duration" not in text and "trajectory" not in text
                return dict({k: fields[k]["enum"][0] for k in names}, request_id=rid, reason="Start")
            assert "next_phase" not in fields
            assert fields["steps"]["minimum"] == fields["steps"]["maximum"] == 3
            for k in ("arm_behavior", "target", "edit"):
                assert fields[k]["required"] == names
            req = json.loads(text.split("\n", 1)[1])
            assert all(len(req["student_eef_trajectory"][k]) == 50 for k in names)
            assess = dict(task_progress=dict(verified_completed=[], currently_attempting="approach", remaining=[]),
                          current_subgoal="approach", execution_status="not_started", execution_evidence="first",
                          expected_next_intent="move", predicted_next_intent="still", intent_status="misaligned",
                          intent_evidence="no motion")
            edit = dict(delta_position=[.01, 0., 0.], delta_rotation_vector=[0., 0., 0.], gripper="closed")
            behavior = dict.fromkeys(names, "follow")
            behavior[names[-1]] = "correct"
            return dict(mode="edit", reason="move", steps=3, correct_steps=2, request_id=rid,
                        edit=dict.fromkeys(names, edit), target=dict.fromkeys(names, {}), assessment=assess,
                        arm_behavior=behavior)

    monkeypatch.setattr(hybrid, "RobotArm", FakeArm)
    controller = hybrid.Hybrid(task, FakeGPT(), names, SimpleNamespace(planner=names), names, .05, 3)
    prompts = controller.plan(tmp_path, obs, 0, 0)
    assert prompts == [hybrid.choices(task)[k][0] for k in names]
    chosen = controller.review(candidate)
    for i, target in enumerate(chosen):
        controller.resolve(target, i, np.zeros((n, 8)))
    assert chosen.shape == (3, n, 8)
    np.testing.assert_array_equal(chosen[:, :-1], candidate[:3, :-1])
    np.testing.assert_array_equal(chosen[2], candidate[2])
    np.testing.assert_allclose(chosen[:2, -1, :7], .01)
    assert np.all(chosen[:2, -1, 7] == -1)
    assert controller.calls == 2


@pytest.mark.parametrize("wrist", [False, True])
def test_seed_batch_resume(tmp_path, monkeypatch, wrist):
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--episodes", "2", "--r1-port", "10",
                                      "--r1-controller", "plan_correct", "--gpus", "gpu0"])
    if wrist:
        sys.argv.extend(["--acg-wrist", "--max-sim-steps", "4000"])
    cases = []

    def run(cmd, **kwargs):
        seed = cmd[cmd.index("--seed")+1]
        assert cmd[cmd.index("--r1-prefix")+1] == "50"
        cases.append((cmd[4], seed))
        folder = Path(cmd[5])
        if wrist:
            assert "--acg-wrist" in cmd and cmd[cmd.index("--max-sim-steps")+1] == "4000"
            assert folder.is_relative_to(tmp_path / "plan_correct/acg_wrist/steps_4000/320x240/live")
        else:
            assert "--acg-wrist" not in cmd and "--max-sim-steps" not in cmd
        folder.mkdir()
        (folder / "metrics.json").write_text('{"success":false}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    batch.main()
    batch.main()
    assert len(set(cases)) == len(cases) == 22
