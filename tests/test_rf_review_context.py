"""Offline replay with two delegated arms and optional GPT-only arms."""
import copy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_gpt6.robofactory import batch, hybrid, r1, review_context as ctx

MODES = ["independent", "joint_context"]
TCP = [0., 0., .25, 1., 0., 0., 0., -1.]


def assessment(changed):
    return dict(task_progress=dict(verified_completed=[], currently_attempting="lift", remaining=[]),
                current_subgoal="lift", execution_status="not_started", execution_evidence="first",
                expected_next_intent="hold", predicted_next_intent="open" if changed else "hold",
                intent_status="misaligned" if changed else "aligned", intent_evidence="gripper command")


def test_partner_perturbation_and_order():
    state = dict(arm_order=["a", "b"], stage="plan_correct", step_id=0, remaining_sim_steps=4,
                 raw_proposal="secret", trajectory_summary="secret")
    original = {name: [TCP.copy() for _ in range(50)] for name in state["arm_order"]}
    changed = copy.deepcopy(original)
    changed["b"][-1][0] += .031

    def packet(mode, preview, reverse=False):
        names = ["b", "a"] if reverse else ["a", "b"]
        req = ctx.arm_requests(state, dict.fromkeys(names, "lift"), preview, 3, mode, [])["a"]
        req["request_id"] = "fixed"
        return json.dumps([req, ctx.arm_schema(req)], sort_keys=True)

    for mode in MODES:
        unchanged = packet(mode, original)
        assert "secret" not in unchanged
        assert (unchanged == packet(mode, changed)) == (mode == "independent")
        assert packet(mode, original, True) == unchanged
    assert packet("independent", original) != packet("joint_context", original)


def test_suger_only_and_tool_isolation(monkeypatch):
    session = ctx.ReviewSessions.__new__(ctx.ReviewSessions)
    session.meter = lambda args, cwd: args
    for key in ("CODEX_API_KEY", "OPENAI_API_KEY", "CODEX_HOME"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError):
        session._factory(["codex"], ".")
    monkeypatch.setenv("CODEX_HOME", "/data6/pxb/codex-homes/suger")
    cmd = session._factory(["unused", "app-server", "--stdio"], ".")
    assert cmd[0].endswith("/codex-suger") and cmd[-2:] == ["app-server", "--stdio"]
    assert "features.shell_tool=false" in cmd and "features.memories=false" in cmd
    assert "features.fast_mode=false" in cmd
    monkeypatch.setenv("OPENAI_API_KEY", "forbidden")
    with pytest.raises(RuntimeError):
        session._factory(["codex"], ".")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("choice", ["edit", "eef"])
def test_partial_correction_returns_to_original_prefix(mode, choice):
    tcp = dict(position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0], gripper_closed=False)
    state = dict(arm_order=["a", "b"], step_id=0, remaining_sim_steps=4, current_eef={"a": tcp, "b": tcp})
    req = ctx.arm_requests(state, {"a": "wait", "b": "lift"}, {"a": [tcp]*50, "b": [tcp]*50},
                           4, mode, [])["b"]
    action = dict(mode=choice, correct_steps=2)
    if choice == "eef":
        action["target"] = dict(tcp, gripper_closed=True)
    else:
        action["edit"] = dict(delta_position=[.01, 0, 0], delta_rotation_vector=[0, 0, 0], gripper="closed")
    reply = dict(request_id=req["request_id"], reason="recover", steps=4,
                 assessment=assessment(True), arms={"b": action})
    raw = np.zeros((50, 2, 8))
    motion, (arm, goals) = ctx.select_arm(req, reply, raw, ["a", "b"])
    assert arm == "b" and len(goals) == 2 and not raw.any()
    np.testing.assert_array_equal(motion[:, 7], [-1, -1, 0, 0])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n,task", [(2, "LiftBarrier"), (3, "CameraAlignment"), (4, "TakePhoto")])
@pytest.mark.parametrize("reverse", [False, True])
def test_private_review_loop(monkeypatch, tmp_path, mode, n, task, reverse):
    names = [f"panda-{i}" for i in range(n)]
    ids = [0, n-1]
    motion = np.full((50, 2, 8), .16, dtype=np.float32)
    motion[:, 1] = .77
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9), pose=None))
    arm = NS(measured=np.eye(4), base=np.eye(4), q=np.zeros(9),
             preview=lambda rows: rows.tolist(), bounded_step=lambda target, q: q + .03)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    monkeypatch.setitem(sys.modules, "robofactory.planner.motionplanner", NS(
        PandaArmMotionPlanningSolver=lambda *a, **kw: NS(planner=[None] * n)))
    monkeypatch.setattr(r1, "proprio", lambda *_: np.zeros((n, 8)))
    if reverse:
        original = ctx.arm_requests
        monkeypatch.setattr(ctx, "arm_requests", lambda *a: dict(reversed(list(original(*a).items()))))

    class RGB(list):
        shape = (1, 240, 320, 3)

    frame = NS(cpu=lambda: NS(numpy=lambda: np.zeros((240, 320, 3), dtype=np.uint8)))
    obs = dict(sensor_data={k: {"rgb": RGB([frame])} for k in r1.camera_names(n, True)})
    issued, clients, events = [], [], []

    class Env:
        unwrapped = NS(agent=NS(agents=[agent] * n), control_freq=20)

        def reset(self, seed):
            return obs, {}

        def step(self, action):
            assert len(clients) == 3 and all(c.closed for c in clients[1:])
            issued.append(np.stack([action[k] for k in names]))
            return obs, 0, False, False, dict(success=len(issued) == 2)

    def post(self, url, data, timeout):
        events.append("R1")
        with np.load(io.BytesIO(data)) as payload:
            assert payload["arm_indices"].tolist() == ids
            assert payload["cameras"].shape == (n+1, 240, 320, 3)
        return NS(raise_for_status=lambda: None, json=lambda: dict(
            actions=motion.tolist(), arm_indices=ids, checkpoint="29999"))

    monkeypatch.setattr("requests.Session.post", post)
    delegated = [names[i] for i in ids]
    goal = dict(points=[dict(until_step=3, tcp=TCP)])

    class Client:
        def __init__(self, cwd, timeout, factory, instructions):
            assert not list(cwd.iterdir()) and tmp_path not in cwd.parents
            self.cwd, self.closed = cwd, False
            self.rpc = NS(total={"totalTokens": 0}, limits=None)
            clients.append(self)

        def review_content(self, prompt, images, schema):
            assert not issued and not self.closed
            assert len(images) == 1 + 2*n and "private reason" not in prompt
            self.rpc.total["totalTokens"] += 10
            req = json.loads(prompt)
            op = req["operation"]
            events.append(op)
            answer = dict(request_id=req["request_id"], reason="plan")
            if op in ("ACT", "BLIND_EXECUTE"):
                assert self is clients[0] and "student_eef_trajectory" not in prompt
                if op == "ACT":
                    return dict(answer, previous_outcome="not_started", decision=dict(
                        action_type="call_r1", skills={k: req["choices"][k][0] if k in delegated else None
                                                      for k in names}))
                assert req["prefix_cap"] == 4
                if n > 2:
                    answer["arms"] = dict.fromkeys(names[1:-1], goal)
                return dict(answer, steps=3)
            assert op == "ARM_REVIEW" and self is not clients[0] and self.rpc.total["totalTokens"] == 10
            target = req["target_arm"]
            assert set(req["instructions"]) == set(delegated)
            assert set(req["student_eef_trajectory"]) == ({target} if mode == "independent" else set(delegated))
            assert req["arm_order"] == names and req["steps"] == 3
            assert schema["properties"]["steps"]["enum"] == [3]
            assert schema["properties"]["arms"]["required"] == [target]
            replace = target == names[-1]
            action = dict(goal, mode="generate") if replace else dict(mode="student")
            answer.update(reason="private reason", assessment=assessment(replace), steps=3, arms={target: action})
            for invalid in (dict(answer, steps=2), dict(answer, arms=dict.fromkeys(delegated, action))):
                with pytest.raises(ValueError):
                    ctx.select_arm(req, invalid, np.zeros((50, n, 8)), [arm]*n)
            return answer

        def close(self):
            self.closed = True

    args = NS(task=task, acg_wrist=True, r1_controller="tool_call", seed=1000,
              r1_port=40000, output=tmp_path, smoke=False, sd="on", jar="on", review_context=mode)
    reviewer = ctx.ReviewSessions(tmp_path, Client, None, "")
    try:
        result = r1.run_r1(Env(), args, NS(append_data=lambda _: None), reviewer, limit=4)
    finally:
        reviewer.close()
    assert all(c.closed and not c.cwd.exists() for c in clients)
    assert events == ["ACT", "R1", "BLIND_EXECUTE", "ARM_REVIEW", "ARM_REVIEW"]
    assert result["success"] and result["steps"] == 2 and result["calls"] == 4
    assert result["tokens"]["totalTokens"] == 40 and result["gpt_reviews"] == 2
    assert result["multi_candidate_rounds"] == result["mixed_keep_change_rounds"] == 1
    np.testing.assert_array_equal(np.stack(issued)[:, 0], motion[:2, 0])
    np.testing.assert_allclose(np.stack(issued)[:, 1:, :7], .03)
    np.testing.assert_allclose(np.stack(issued)[:, 1:, 7], -1.)
    record = json.loads((tmp_path / "decisions.jsonl").read_text())
    assert record["requested"] == 3 and record["executed_ticks"] == 2


@pytest.mark.parametrize("mode", MODES)
def test_batch_modes(monkeypatch, tmp_path, mode):
    args = ["batch", str(tmp_path), "--gpus", "uuid", "--r1-port", "41000", "--r1-controller",
            "tool_call", "--case", "TakePhoto:1000", "--review-context", mode]
    for switch in ("--sd", "--jar"):
        monkeypatch.setattr(sys, "argv", args + [switch, "off"])
        with pytest.raises(SystemExit):
            batch.main()

    def run(cmd, **kwargs):
        output = Path(cmd[5])
        assert mode in output.parts and cmd[cmd.index("--review-context")+1] == mode
        output.mkdir()
        (output / "metrics.json").write_text('{"success": true}')
        return NS(returncode=0)

    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(batch.subprocess, "run", run)
    batch.main()
    manifest = json.loads(next(tmp_path.rglob("manifest-*.json")).read_text())
    assert manifest["review_context"] == mode and manifest["account"] == "suger"
