import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.robofactory import adaptive, batch, hybrid, risk, uncertainty


def fk(joints):
    pose = np.eye(4)
    pose[:3, 3] = joints[:3]
    return pose


def test_multi_arm_precision_and_continuous_grip():
    names = ["panda-0", "panda-1"]
    guard = risk.Risk(names)
    arms = [SimpleNamespace(fk=fk)] * 2
    samples = np.zeros((3, 50, 2, 8))
    samples[..., 7] = 1

    def decision(skips=0, remaining=2500):
        return uncertainty.gate(samples, arms, [1, 1], remaining, risk=guard, skips=skips)

    guard.reviewed({"arms": {names[0]: {"precision": "low"}, names[1]: {"precision": "high"}}})
    samples[0, :, 0, 0] = .025
    assert decision()["skip_steps"] == 15
    assert decision(1)["reason"] == "precision_limit"
    assert decision(remaining=4)["skip_steps"] == 4
    samples[1, 3, 1, 0] = .016
    assert decision()["reason"] == "dispersion"
    guard.precision = ["low", "low"]
    assert decision()["skip_steps"] == 50
    samples[2, 3, 1, 7] = .75
    assert decision()["reason"] == "dispersion"
    samples[2, 3, 1, 7] = .76
    assert decision()["skip_steps"] == 50
    samples[1, 18, 1, 7] = -.1
    assert decision()["skip_steps"] == 18


def test_slip_and_empty_close_debounce():
    guard = risk.Risk(["panda-0", "panda-1"])
    for w in [.011, .012, .011]:
        assert not guard.monitor([-1, 1], [w, .08])
    assert guard.holding.tolist() == [True, False]
    for _ in range(2):
        assert not guard.monitor([-1, -1], [0., 0.])
    assert guard.monitor([-1, -1], [0., 0.]) == {"panda-0": "possible_slip", "panda-1": "possible_empty_close"}
    assert not guard.monitor([-1, -1], [0., 0.])
    assert guard.alert and guard.interruptions == 1
    with pytest.raises(ValueError):
        guard.reviewed({"arms": {k: {"precision": "unknown"} for k in guard.names}})
    assert guard.alert
    guard.reviewed({"arms": {k: {"precision": "low"} for k in guard.names}})
    assert guard.alert is None
    assert not guard.monitor([1, 1], [.03, .08])


def test_risk_schema():
    req = dict(request_id="id", arm_order=["panda-0"], remaining_sim_steps=1, prefix_cap=1,
               choices={"panda-0": ["Wait."]}, release_policy="adaptive", stage="plan_correct")
    assert "precision" not in adaptive.schema(req)["properties"]["arms"]["properties"]["panda-0"]["anyOf"][0]["required"]
    req["risk_adaptive"] = True
    for s in [adaptive.schema(req), hybrid.joint_schema(req)["properties"]["review"]["anyOf"][1]]:
        for mode in s["properties"]["arms"]["properties"]["panda-0"]["anyOf"]:
            assert "precision" in mode["required"]
        assert s["properties"]["steps"]["maximum"] == 1


def test_sparse_cases_and_resume(tmp_path, monkeypatch):
    seen = []

    def run(cmd, **kwargs):
        ep = batch.Path(cmd[5])
        seen.append((cmd[4], cmd[cmd.index("--seed") + 1], cmd[cmd.index("--max-sim-steps") + 1]))
        ep.mkdir()
        (ep / "metrics.json").write_text(json.dumps({"success": True}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--gpus", "gpu", "--r1-controller", "joint_risk",
                                     "--r1-port", "5000", "--acg-wrist", "--max-sim-steps", "2500",
                                     "--case", "PickMeat:1001", "--case", "PassShoe:1000"])
    batch.main()
    batch.main()
    assert seen == [("PickMeat", "1001", "2500"), ("PassShoe", "1000", "2500")]


def test_risk_rollout_interrupt_and_final_tick(tmp_path, monkeypatch):
    from r1_gpt6.robofactory import r1

    ctrl = hybrid.Hybrid("PickMeat", None, ["panda-0"], SimpleNamespace(planner=[None]), [None],
                         .05, 2500, joint=True, risk=True)
    ctrl.folder = tmp_path
    ctrl.arms = [SimpleNamespace(fk=fk)]
    ctrl.prompts = {"panda-0": "Grasp the meat."}
    ctrl.last_grip = [1]
    ctrl.state = dict(remaining_sim_steps=2500, current_state={}, current_eef={})
    ctrl.previous = dict(instructions=ctrl.prompts)
    ctrl.risk.precision = ["low"]
    samples = np.zeros((3, 50, 1, 8))
    samples[..., 7] = .7
    _, selected = ctrl.screen(samples)
    assert len(selected) == 15 and ctrl.risk.precision == ["high"]
    assert ctrl.risk.monitor([-1], [0]) == {}
    ctrl.risk.monitor([-1], [0])
    assert ctrl.risk.monitor([-1], [0])
    monkeypatch.setattr(ctrl, "review", lambda chunk, after_switch: chunk[:1])
    ctrl.screen(samples)
    assert json.loads((tmp_path / "gate.json").read_text())["reason"] == "grip_alert"

    # Use a small simulation stub with a genuine Hybrid for the actual step loop.
    class FakeEnv:
        unwrapped = SimpleNamespace(agent=SimpleNamespace(robot=SimpleNamespace(pose=None)), control_freq=20)
        ticks = 0

        def reset(self, seed):
            return obs, {}

        def step(self, action):
            self.ticks += 1
            return obs, 0, False, self.ticks == 2500, {"success": self.ticks == 2500}

    frame = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros((1, 1, 3), dtype=np.uint8)))
    obs = {"sensor_data": {"head_camera": {"rgb": [frame]}}}
    monkeypatch.setitem(sys.modules, "robofactory.planner.motionplanner", SimpleNamespace(
        PandaArmMotionPlanningSolver=lambda *a, **k: SimpleNamespace(planner=[None])))
    monkeypatch.setattr(r1, "proprio", lambda *a: np.zeros((1, 8)))
    monkeypatch.setattr(r1, "infer", lambda *a: (-np.ones((50, 1, 8)), "29999"))
    monkeypatch.setattr(hybrid, "RobotArm", lambda *a: SimpleNamespace(q=np.zeros(9), measured=np.eye(4), fk=fk))
    monkeypatch.setattr(hybrid, "png", lambda *a: b"")
    monkeypatch.setattr(hybrid.Hybrid, "ask", lambda self, prompt, images, schema: dict(
        {"panda-0": self.options["panda-0"][0]}, request_id=json.loads(prompt)["request_id"]))

    def review(self, chunk, after_switch):
        self.corrections = {}
        reply = {"arms": {"panda-0": {"precision": "high", "mode": "student"}}, "steps": 50}
        self.risk.reviewed(reply)
        self.previous = dict(instructions=self.prompts, review=reply)
        return chunk

    monkeypatch.setattr(hybrid.Hybrid, "review", review)
    args = SimpleNamespace(task="PickMeat", acg_wrist=False, r1_controller="joint_risk",
                           seed=1001, output=tmp_path, smoke=False)
    m = r1.run_r1(FakeEnv(), args, SimpleNamespace(append_data=lambda _: None),
                  SimpleNamespace(rpc=SimpleNamespace(total=None)), limit=2500)
    assert m["success"] and m["steps"] == 2500 and m["gripper_alerts"] == 1
    assert json.loads((tmp_path / "decision_0000/execution.json").read_text())["stop"] == 3
    assert json.loads((tmp_path / "decision_0001/gate.json").read_text())["reason"] == "grip_alert"
