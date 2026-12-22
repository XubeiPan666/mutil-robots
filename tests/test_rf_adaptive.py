"""Adaptive RoboFactory planning, per-arm execution and batch routing."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.robofactory import adaptive, batch, hybrid
from r1_gpt6.robofactory.tasks import TASKS


def assessment():
    return dict(task_progress=dict(verified_completed=[], currently_attempting="approach", remaining=[]),
                current_subgoal="approach", execution_status="not_started", execution_evidence="initial",
                expected_next_intent="approach", predicted_next_intent="retreat", intent_status="misaligned",
                intent_evidence="moves away")


def point(end, grip):
    return dict(until_step=end, tcp=[0, 0, .1, 1, 0, 0, 0, grip])


@pytest.mark.parametrize("limit", [2500, 13])
def test_fixed_joint_rejects_short_review_and_preserves_per_arm_edits(limit):
    n = min(50, limit)
    names = ["panda-" + str(i) for i in range(4)]
    pose = dict(position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0], gripper_closed=False)
    req = dict(request_id="id", step_id=0, arm_order=names, prefix_cap=n, remaining_sim_steps=limit,
               release_policy="fixed50", current_eef=dict.fromkeys(names, pose),
               student_eef_trajectory={k: [pose] * 50 for k in names})
    reply = dict(request_id="id", steps=n, assessment=assessment(), reason="repair", arms={
        names[0]: dict(mode="student"),
        names[1]: dict(mode="edit", correct_steps=5, edit=dict(
            delta_position=[.03, 0, 0], delta_rotation_vector=[0, 0, 0], gripper="open")),
        names[2]: dict(mode="eef", correct_steps=n, target=dict(pose, gripper_closed=True)),
        names[3]: dict(mode="generate", points=[point(3, 1), point(n, -1)]),
    })
    chunk = np.zeros((50, 4, 8))
    for invalid in (n - 1, n + 1):
        with pytest.raises(ValueError, match="exactly"):
            adaptive.select(req, dict(reply, steps=invalid), chunk, [None] * 4)
    selected, corrections = adaptive.select(req, reply, chunk, [None] * 4)
    assert selected.shape == (n, 4, 8)
    assert [len(corrections[i][1]) for i in (1, 2, 3)] == [5, n, n]
    assert not selected[:, 0].any() and not selected[5:, 1].any()
    reply["arms"][names[3]]["points"][-1]["until_step"] -= 1
    with pytest.raises(ValueError, match="Last until_step"):
        adaptive.select(req, reply, chunk, [None] * 4)


@pytest.mark.parametrize("task", TASKS)
def test_adaptive_loop(task, monkeypatch, tmp_path):
    names = [f"panda-{i}" for i in range(TASKS[task][0])]
    tcp = dict(position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0], gripper_closed=False)
    modes = [
        dict(mode="generate", points=[point(2, 1), point(5, -1)]),
        dict(mode="student"),
        dict(mode="edit", correct_steps=3,
             edit=dict(delta_position=[.03, 0, 0], delta_rotation_vector=[0, 0, 0], gripper="open")),
        dict(mode="eef", correct_steps=2, target=dict(tcp, gripper_closed=True)),
    ]

    class Reviewer:
        rpc = SimpleNamespace(total={}, limits={})

        def review_content(self, prompt, images, schema):
            req = json.loads(prompt)
            assert req["skill_guidance"] == adaptive.SKILLS[task]
            assert req["remaining_sim_steps"] == 7
            if req["operation"] == "PLAN":
                return dict(request_id=req["request_id"], reason="start", **{k: req["choices"][k][0] for k in names})
            assert schema["properties"]["steps"]["maximum"] == 7
            assert all(len(path) == 50 for path in req["student_eef_trajectory"].values())
            return dict(request_id=req["request_id"], steps=5, assessment=assessment(), reason="fix",
                        arms=dict(zip(names, modes)))

    arm = SimpleNamespace(measured=np.eye(4), q=np.zeros(9), preview=lambda rows: [tcp] * len(rows),
                          bounded_step=lambda target, q: q + .01)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    ctrl = hybrid.Hybrid(task, Reviewer(), names, SimpleNamespace(planner=names), names, .05, 7, dynamic=True)
    ctrl.plan(tmp_path, dict(sensor_data={}), 0, 0)
    candidate = np.zeros((50, len(names), 8), dtype=np.float32)
    chosen = ctrl.review(candidate)
    assert chosen.shape == (5, len(names), 8)
    for i, target in enumerate(chosen):
        ctrl.resolve(target, i, np.zeros((len(names), 8)))
    assert not candidate.any()
    np.testing.assert_array_equal(chosen[:, 0, 7], [1, 1, -1, -1, -1])
    if len(names) == 4:
        assert not chosen[:, 1].any()
        np.testing.assert_array_equal(chosen[:, 2, 7], [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(chosen[:, 3, 7], [-1, -1, 0, 0, 0])
        assert not chosen[3:, 2:].any()
    record = dict(issued_grippers=chosen[:3, :, 7].tolist())
    ctrl.record(chosen[:3], record)
    assert record["requested_steps"] == 5 and record["executed_steps"] == 3
    assert record["modes"][names[0]] == "generate" and ctrl.last_grip[0] == -1


@pytest.mark.parametrize("ends", [[], [0], [3], [2, 2], [1, 4], [True, 2]])
def test_invalid_generation(ends):
    with pytest.raises(ValueError):
        adaptive.generated([point(end, 1) for end in ends], 2)


def test_remaining_budget_and_failure_gate():
    req = dict(request_id="a", arm_order=["panda-0"], step_id=0, prefix_cap=50, remaining_sim_steps=2)
    reply = dict(request_id="a", steps=3, reason="retry", assessment=assessment(),
                 arms={"panda-0": dict(mode="generate", points=[point(2, 1)])})
    chunk = np.zeros((50, 1, 8))
    with pytest.raises(ValueError, match="1..2"):
        adaptive.select(req, reply, chunk, [None])
    reply["steps"] = 2
    reply["assessment"]["intent_status"] = "aligned"
    with pytest.raises(ValueError, match="Takeover"):
        adaptive.select(req, reply, chunk, [None])
    reply["arms"]["panda-0"] = dict(mode="student")
    assert len(adaptive.select(req, reply, chunk, [None])[0]) == 2


def test_shared_gpu_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--episodes", "5", "--r1-port", "12345",
                                      "--r1-controller", "adaptive", "--gpus", "gpu7", "--workers-per-gpu", "4",
                                      "--acg-wrist", "--max-sim-steps", "4000"])
    seen = []

    def run(cmd, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "gpu7"
        assert cmd[cmd.index("--r1-controller")+1] == "adaptive"
        assert "--acg-wrist" in cmd and cmd[cmd.index("--max-sim-steps")+1] == "4000"
        seen.append((cmd[4], int(cmd[cmd.index("--seed")+1])))
        folder = Path(cmd[5])
        assert folder.is_relative_to(tmp_path / "adaptive/acg_wrist/steps_4000/320x240/live")
        folder.mkdir()
        (folder / "metrics.json").write_text('{"success":true}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    batch.main()
    batch.main()
    assert len(seen) == 55
    assert set(seen) == {(task, seed) for task in TASKS for seed in range(1000, 1005)}
