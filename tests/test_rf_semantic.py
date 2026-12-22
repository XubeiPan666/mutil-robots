import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.robofactory import batch, hybrid, semantic, uncertainty


def fk(q):
    m = np.eye(4)
    m[:3, 3] = q[:3]
    m[:2, :2] *= -1 if q[3] else 1
    return m


def test_prefix_risk_deadline_and_budget():
    names = ["panda-0", "panda-1"]
    arms = [SimpleNamespace(fk=fk)] * 2
    gate = semantic.SemanticGate(names)
    draws = np.zeros((3, 50, 2, 8))
    draws[0, :, :, 3] = 1
    draws[1, :, :, 7] = -1
    draws[2, :, 0, 0] = .015
    draws[2, 1, 1, 0] = .015

    def screen(force=None, remaining=100):
        return uncertainty.gate(draws, arms, None, remaining, force=force, semantic_gate=gate)

    assert screen("first")["reason"] == "first"
    reply = dict(steps=10, arms={names[0]: dict(precision="low", expected_horizon=70),
                                 names[1]: dict(precision="high", expected_horizon=62)})
    gate.reviewed(reply, 100)
    result = screen()
    assert result["skip_steps"] == 1 and result["joint_risk"][:2] == pytest.approx([10, 20])
    assert result["limits_mm"] == [18, 9]
    assert screen("new_skill")["skip_steps"] == 0
    gate.record(10, 2, False)
    assert gate.remaining == [70, 62] and gate.price == pytest.approx(18.9)
    draws[2, 0, 1, 0] = .015
    assert screen()["reason"] == "dispersion"
    draws[2, :, 1, 0] = 0
    assert screen()["skip_steps"] == 50
    gate.record(50, 2, True)
    assert screen()["skip_steps"] == 12 and screen(remaining=4)["skip_steps"] == 4
    gate.record(12, 2, True)
    assert screen()["reason"] == "horizon"
    assert gate.price == pytest.approx(18.28)
    for invalid in (None, True, -1, 101, 1.2):
        reply["arms"][names[1]]["expected_horizon"] = invalid
        with pytest.raises(ValueError):
            gate.reviewed(reply, 100)
        assert gate.remaining == [8, 0]


def test_review_switch_deadline_and_no_fixed_skip_cap(tmp_path, monkeypatch):
    names = ["panda-0"]
    choices = hybrid.choices("StackCube")[names[0]]
    operations = []

    class Reviewer:
        rpc = SimpleNamespace(total={}, limits={})

        def review_content(self, text, images, schema):
            req = json.loads(text)
            rid, op = req["request_id"], req["operation"]
            operations.append(op)
            if op == "PLAN":
                return dict(request_id=rid, reason="start", **{names[0]: choices[0]})
            if op == "JOINT":
                assert req["previous"]["review"] is None
                schema = schema["properties"]["review"]["anyOf"][1]
            for option in schema["properties"]["arms"]["properties"][names[0]]["anyOf"]:
                assert {"expected_horizon", "precision"} <= set(option["required"])
            if op == "JOINT":
                return dict(request_id=rid, reason="switch", review=None, **{names[0]: choices[-1]})
            assessment = dict(task_progress=dict(verified_completed=[], currently_attempting="move", remaining=[]),
                              current_subgoal="move", execution_status="progressing" if req["step_id"] else "not_started",
                              execution_evidence="ok", expected_next_intent="move", predicted_next_intent="move",
                              intent_status="aligned", intent_evidence="ok")
            return dict(request_id=rid, reason="ok", steps=3, assessment=assessment,
                        arms={names[0]: dict(mode="student", precision="low",
                                             expected_horizon=0 if req["step_id"] else 111)})

    arm = SimpleNamespace(q=np.zeros(9), measured=np.eye(4), fk=fk, preview=lambda rows: rows.tolist())
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    ctrl = hybrid.Hybrid("StackCube", Reviewer(), names, SimpleNamespace(planner=names), names, .05, 2500,
                         joint=True, semantic=True)
    draws = np.zeros((3, 50, 1, 8))
    steps = 0
    for i, n in enumerate([3, 50, 50, 11, 3]):
        folder = tmp_path / str(i)
        folder.mkdir()
        ctrl.plan(folder, {"sensor_data": {}}, steps, i)
        _, selected = ctrl.screen(draws)
        if i == 4:
            assert selected is None and ctrl.prompts[names[0]] == choices[-1]
            _, selected = ctrl.screen(draws, after_switch=True)
            assert json.loads((folder / "switched_gate.json").read_text())["reason"] == "new_skill"
        assert len(selected) == n
        record = dict(issued_grippers=selected[:, :, 7].tolist())
        ctrl.record(selected, record)
        steps += n
    assert operations == ["PLAN", "REVIEW", "JOINT", "REVIEW"]
    assert ctrl.risk is None and ctrl.skips == 3 and ctrl.semantic.remaining == [0]
    assert record["semantic"]["calls"] == 2
    assert ctrl.semantic.price == pytest.approx(18 + .5 * (4 - .02 * steps))


def test_semantic_batch_matrix(tmp_path, monkeypatch):
    seen = []

    def run(cmd, **kwargs):
        assert cmd[cmd.index("--max-sim-steps") + 1] == "2500"
        assert cmd[cmd.index("--r1-prefix") + 1] == "50"
        assert "--acg-wrist" in cmd and "joint_semantic" in cmd
        seen.append((cmd[4], int(cmd[cmd.index("--seed") + 1])))
        ep = batch.Path(cmd[5])
        ep.mkdir()
        (ep / "metrics.json").write_text(json.dumps({"success": False}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--gpus", "a", "b", "--workers-per-gpu", "3",
                                     "--r1-controller", "joint_semantic", "--r1-port", "5000", "--r1-port", "5001",
                                     "--acg-wrist", "--max-sim-steps", "2500", "--seed", "1000", "--episodes", "2"])
    batch.main()
    batch.main()
    assert len(seen) == 22 and set(seen) == {(task, seed) for task in batch.TASKS for seed in (1000, 1001)}
