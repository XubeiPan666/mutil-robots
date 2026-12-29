"""Offline simulation of the no-review tool routes, including mixed arm assignments."""
import io
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_gpt6.robofactory import batch, hybrid, r1, tool_schema
from r1_gpt6.robofactory.tasks import TASKS


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("route", ["all", "mixed", "direct", "without_both"])
def test_blind_loop(tmp_path, monkeypatch, task, route):
    n = TASKS[task][0]
    names = [f"panda-{i}" for i in range(n)]
    ids = list(range(0, n, 2)) if route == "mixed" else list(range(n))
    if route == "direct":
        ids = []
    sd = "off" if route == "without_both" else "on"
    assert "TOOL_REVIEW" not in tool_schema.instructions(sd, "off")
    tcp = [0., 0., .2, 1., 0., 0., 0., -1.]
    raw = np.random.default_rng(19).uniform(-.9, .9, (50, len(ids), 8)).astype(np.float32)
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9), pose=None))
    planner = NS(TOPP=lambda path, dt, verbose: (None, path, None, None))
    arm = NS(measured=np.eye(4), base=np.eye(4), q=np.zeros(9), planner=planner,
             bounded_step=lambda target, q: q + .03)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    monkeypatch.setitem(sys.modules, "robofactory.planner.motionplanner", NS(
        PandaArmMotionPlanningSolver=lambda *a, **kw: NS(planner=[planner] * n)))
    monkeypatch.setattr(r1, "proprio", lambda *_: np.zeros((n, 8)))
    frame = NS(cpu=lambda: NS(numpy=lambda: np.zeros((240, 320, 3), dtype=np.uint8)))
    obs = dict(sensor_data={k: {"rgb": [frame]} for k in r1.camera_names(n, True)})
    events, issued = [], []
    folder = tmp_path / "decision_0000"

    class Env:
        unwrapped = NS(agent=NS(agents=[agent] * n) if n > 1 else agent, control_freq=20)

        def reset(self, seed):
            return obs, {}

        def step(self, a):
            issued.append(np.stack([a[k] for k in names]) if n > 1 else a[None])
            return obs, 0, False, len(issued) == 2, dict(success=len(issued) == 2)

    def post(self, url, data, timeout):
        events.append("R1")
        with np.load(io.BytesIO(data)) as payload:
            assert payload["arm_indices"].tolist() == ids
        return NS(raise_for_status=lambda: None, json=lambda: dict(
            actions=raw.tolist(), arm_indices=ids, checkpoint="29999"))

    monkeypatch.setattr("requests.Session.post", post)

    class Reviewer:
        rpc = NS(total={}, limits={})

        def review_content(self, prompt, images, schema):
            assert not issued and not (folder / "prediction.npy").exists()
            assert images and "student_eef_trajectory" not in prompt
            req = json.loads(prompt)
            events.append(req["operation"])
            reply = dict(request_id=req["request_id"], reason="proceed")
            if req["operation"] == "ACT":
                choice = dict(action_type="call_r1", skills={
                    k: req["choices"][k][0] if i in ids else None for i, k in enumerate(names)})
                if not ids:
                    choice = dict(action_type="direct", points=[tcp * n])
                if sd == "off":
                    choice["steps"] = 2
                return dict(reply, previous_outcome="not_started", decision=choice)
            assert req["operation"] == "BLIND_EXECUTE"
            assert req["prefix_cap"] == 2
            assert set(req["instructions"]) == {names[i] for i in ids}
            free = [k for i, k in enumerate(names) if i not in ids]
            assert req["generate_for"] == free
            assert "assessment" not in schema["properties"]
            assert ("arms" in schema["properties"]) == bool(free)
            if free:
                assert list(schema["properties"]["arms"]["properties"]) == free
                reply["arms"] = {k: dict(points=[dict(until_step=2, tcp=tcp)]) for k in free}
            return dict(reply, steps=2)

    args = NS(task=task, acg_wrist=False, r1_controller="tool_call", seed=1000,
              r1_port=40000, output=tmp_path, smoke=False, sd=sd, jar="off")
    result = r1.run_r1(Env(), args, NS(append_data=lambda _: None), Reviewer(), limit=2)
    second = bool(ids) and sd == "on"
    assert events == ["ACT"] + (["R1"] if ids else []) + (["BLIND_EXECUTE"] if second else [])
    assert result["success"] and result["steps"] == 2
    assert result["calls"] == 1 + second and result["blind_requests"] == int(second)
    assert result["gpt_reviews"] == result["changed_decisions"] == 0
    assert result["r1_predictions"] == len(ids)
    assert not (folder / "review_request.json").exists()
    if ids:
        np.testing.assert_array_equal(np.stack(issued)[:, ids], raw[:2])
        for i in set(range(n)) - set(ids):
            assert issued[0][i, 0] == pytest.approx(.03)
            assert issued[0][i, 7] == -1


def test_cannot_override_delegated_arms():
    req = dict(arm_order=["a", "b"], instructions={"a": "lift"}, prefix_cap=2, request_id="x")
    arm = dict(points=[dict(until_step=2, tcp=[0, 0, 0, 1, 0, 0, 0, 1])])
    good = dict(request_id="x", steps=2, reason="move", arms={"b": arm})
    for change in [dict(arms={"a": arm, "b": arm}), dict(arms={}), dict(steps=3),
                   dict(steps=True), dict(steps=1), dict(arms={"b": dict(arm, mode="edit")})]:
        with pytest.raises(ValueError):
            tool_schema.blind_select(req, dict(good, **change), np.zeros((50, 2, 8)), ["a", "b"])


def test_blind_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--gpus", "gpu", "--r1-port", "42000",
                                     "--case", "PassShoe:1000", "--jar", "off"])
    with pytest.raises(SystemExit):
        batch.main()
    sys.argv.extend(["--r1-controller", "tool_call"])

    def run(cmd, **kw):
        from pathlib import Path
        output = Path(cmd[5])
        assert "without_jar" in output.parts and cmd[cmd.index("--jar")+1] == "off"
        output.mkdir()
        (output / "metrics.json").write_text('{"success":true}')
        return NS(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    batch.main()
