"""CPU checks with no network, model weights, or simulator."""
import io
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_gpt6.robofactory import adaptive, batch, hybrid, r1, report, serve_r1, tool_schema
from r1_gpt6.robofactory.tasks import TASKS
from r1_gpt6.robofactory.tool_guidance import task_guidance


TCP = [0., 0., .2, 1., 0., 0., 0., -1.]


@pytest.mark.parametrize("task", TASKS)
def test_route(task):
    goal, guidance = task_guidance(task)
    assert TASKS[task][1] in goal and adaptive.SKILLS[task] in guidance
    assert "[ACTIONS AND ARM ROLES]" in goal and "[FAILURE RECOVERY]" in guidance
    if task == "TakePhoto":
        assert "20 cm" in goal and "at the same time" in goal
        assert "BOTH camera grippers OPEN" in guidance and "both sides" in guidance
    options = hybrid.choices(task)
    req = dict(choices=options, max_points=2, request_id="id", step_id=0)
    reply = dict(request_id="id", previous_outcome="not_started", reason="move",
                 decision=dict(action_type="direct", points=[TCP * len(options)]))
    assert tool_schema.parse_act(req, reply)[1].shape == (1, len(options), 8)
    reply["decision"]["points"] *= 3
    with pytest.raises(ValueError):
        tool_schema.parse_act(req, reply)
    skills = dict.fromkeys(options)
    reply["decision"] = dict(action_type="call_r1", skills=skills)
    name = list(options)[-1]
    for invalid in (None, "unknown skill"):
        skills[name] = invalid
        with pytest.raises(ValueError):
            tool_schema.parse_act(req, reply)
    skills[name] = options[name][0]
    assert tool_schema.parse_act(req, reply) == ({name: skills[name]}, None)
    reply["request_id"] = "stale"
    with pytest.raises(ValueError):
        tool_schema.parse_act(req, reply)


def test_subset_preserves_original_noise_camera_and_state():
    seen = []

    def infer(example, noise):
        seen.append((example["state"][0], example["image"]["left_wrist_0_rgb"][0, 0, 0],
                     example["prompt"], example["image_mask"]["left_wrist_0_rgb"]))
        return dict(actions=noise[:, :8])

    args = NS(infer=infer), np.arange(32).reshape(4, 8), np.stack(
        [np.full((240, 320, 3), i, np.uint8) for i in range(5)])
    full = serve_r1.predict(*args, list("abcd"), 1000, 1)
    for indices in ([3], [3, 1]):
        seen.clear()
        sub = serve_r1.predict(*args, ["abcd"[i] for i in indices], 1000, 1, indices)
        assert seen == [(8*i, i+1, "abcd"[i], True) for i in indices]
        np.testing.assert_array_equal(sub, full[:, indices])
    for bad in ([], [1, 1], [-1], [4], [True]):
        with pytest.raises(ValueError):
            serve_r1.predict(*args, ["a"]*len(bad), 1000, 1, bad)


def assessment():
    return dict(task_progress=dict(verified_completed=[], currently_attempting="grasp", remaining=[]),
                current_subgoal="grasp", execution_status="progressing", execution_evidence="approaching",
                expected_next_intent="close", predicted_next_intent="close",
                intent_status="aligned", intent_evidence="closing")


def test_unrequested_arms_cannot_use_fake_candidates():
    names = ["panda-0", "panda-1"]
    req = dict(arm_order=names, step_id=1, stage="plan_correct", request_id="r", operation="TOOL_REVIEW",
               prefix_cap=2, remaining_sim_steps=2, instructions={names[1]: "grasp"})
    student = dict(mode="student")
    generated = dict(mode="generate", points=[dict(until_step=2, tcp=TCP)])
    reply = dict(request_id="r", reason="hold", assessment=assessment(), steps=2,
                 arms=dict.fromkeys(names, student))
    chunk = np.ones((50, 2, 8))
    with pytest.raises(ValueError, match="Only generate"):
        adaptive.select(req, reply, chunk, names)
    reply["arms"][names[0]] = generated
    assert set(adaptive.select(req, reply, chunk, names)[1]) == {0}
    reply["arms"][names[1]] = generated
    with pytest.raises(ValueError, match="Takeover"):
        adaptive.select(req, reply, chunk, names)
    reply["assessment"]["intent_status"] = "misaligned"
    assert set(adaptive.select(req, reply, chunk, names)[1]) == {0, 1}


@pytest.mark.parametrize("direct_only", [False, True])
@pytest.mark.parametrize("context", ["default", "independent", "joint_context"])
def test_controller_loop(monkeypatch, tmp_path, direct_only, context):
    names = ["panda-0", "panda-1"]
    seen = []
    actions = []
    planner = NS(TOPP=lambda path, dt, verbose: (None, path, None, None))
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9), pose=None))
    arm = NS(measured=np.eye(4), base=np.eye(4), q=np.zeros(9), planner=planner,
             preview=lambda rows: rows.tolist(), bounded_step=lambda target, q: q + .03)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    monkeypatch.setitem(sys.modules, "robofactory.planner.motionplanner", NS(
        PandaArmMotionPlanningSolver=lambda *a, **k: NS(planner=[planner, planner])))
    monkeypatch.setattr(r1, "proprio", lambda *_: np.zeros((2, 8)))
    frame = NS(cpu=lambda: NS(numpy=lambda: np.zeros((240, 320, 3), dtype=np.uint8)))
    obs = dict(sensor_data={k: {"rgb": [frame]} for k in r1.camera_names(2, True)})

    class Env:
        unwrapped = NS(agent=NS(agents=[agent, agent]), control_freq=20)

        def reset(self, seed):
            return obs, {}

        def step(self, action):
            actions.append(action)
            return obs, 0, False, len(actions) == 4, dict(success=len(actions) == 4)

    def post(self, url, data, timeout):
        assert not direct_only and len(actions) == 2
        seen.append("R1")
        with np.load(io.BytesIO(data)) as payload:
            assert payload["arm_indices"].tolist() == [1]
            assert payload["cameras"].shape == (3, 240, 320, 3)
        return NS(raise_for_status=lambda: None, json=lambda: dict(
            actions=np.ones((50, 1, 8)).tolist(), arm_indices=[1], checkpoint="29999"))

    monkeypatch.setattr("requests.Session.post", post)

    class Reviewer:
        rpc = NS(total={"totalTokens": 100}, limits={})

        def isolated(self, *, single):
            assert single and context != "default"
            return nullcontext()

        def review_content(self, prompt, images, schema):
            if not images:
                assert "validation failed" in prompt
                return dict(request_id=self.rid, reason="accept", steps=2, assessment=assessment(),
                            arms={"panda-0": dict(mode="generate", points=[dict(until_step=2, tcp=TCP)]),
                                  "panda-1": dict(mode="student")})
            req = json.loads(prompt)
            assert (req["task"], req["skill_guidance"]) == task_guidance("PassShoe")
            op = req["operation"]
            seen.append(op)
            self.rid = req["request_id"]
            assert len(images) == (10 if actions else 5)
            if op == "ACT":
                assert "student_eef_trajectory" not in req
                if not actions or direct_only:
                    return dict(request_id=self.rid, reason="approach",
                                previous_outcome="progressing" if actions else "not_started",
                                decision=dict(action_type="direct", points=[TCP * 2]))
                assert req["previous"]["execution"]["executed_steps"] == 2
                return dict(request_id=self.rid, previous_outcome="failed", reason="retry",
                            decision=dict(action_type="call_r1", skills={
                                names[0]: None, names[1]: req["choices"][names[1]][0]}))
            assert len(actions) == 2 and req["prefix_cap"] == 2
            assert list(req["student_eef_trajectory"]) == [names[1]]
            assert len(req["student_eef_trajectory"][names[1]]) == 50
            fields = schema["properties"]["arms"]["properties"]
            assert fields[names[0]]["properties"]["mode"]["enum"] == ["generate"]
            assert len(fields[names[1]]["anyOf"]) == 4
            return dict(request_id="discard", steps=2, arms={})

    args = NS(task="PassShoe", acg_wrist=False, r1_controller="tool_call", seed=1000, review_context=context,
              r1_port=40000, output=tmp_path, smoke=False)
    result = r1.run_r1(Env(), args, NS(append_data=lambda _: None), Reviewer(), limit=4)
    assert result["success"] and result["steps"] == len(actions) == 4
    assert seen == (["ACT", "ACT"] if direct_only else ["ACT", "ACT", "R1", "TOOL_REVIEW"])
    assert result["calls"] == (2 if direct_only else 4)
    assert result["direct_points"] == (2 if direct_only else 1)
    assert result["tool_calls"] == result["r1_predictions"] == int(not direct_only)
    assert result["tool_after_failed_direct"] == int(not direct_only)
    if not direct_only:
        assert result["recovery_outcomes"] == {"episode_success": 1}
        assert result["proposal_modes"] == {"student": 1}
        assert result["retries"] == 1
        assert np.all(actions[-1][names[1]] == 1)
        assert actions[-1][names[0]][0] == pytest.approx(.03)
        assert actions[-1][names[0]][7] == -1
    report.report_tools([dict(result, task=args.task, seconds=1.)])


def test_batch_controller(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--gpus", "gpu", "--r1-controller", "tool_call",
                                      "--case", "PassShoe:1000", "--acg-wrist", "--max-sim-steps", "2500"])
    with pytest.raises(SystemExit):
        batch.main()
    sys.argv.extend(["--r1-port", "40000"])

    def run(cmd, **kwargs):
        assert cmd[cmd.index("--r1-controller")+1] == "tool_call"
        folder = tmp_path / "tool_call/acg_wrist/steps_2500/320x240/live/1000/PassShoe"
        assert str(folder) in cmd[5]
        from pathlib import Path
        output = Path(cmd[5])
        output.mkdir()
        (output / "metrics.json").write_text('{"success":true}')
        return NS(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    batch.main()


@pytest.mark.parametrize("task", TASKS)
def test_without_sd(monkeypatch, tmp_path, task):
    from r1_gpt6.robofactory.tool_policy import ToolPolicy

    options = hybrid.choices(task)
    names = list(options)
    assert len(names) == TASKS[task][0]
    skills = {k: choices[0] for k, choices in options.items()}
    seen = []
    policy = ToolPolicy.__new__(ToolPolicy)
    policy.names, policy.options, policy.limit = names, options, 4000
    policy.folder, policy.arms, policy.images = tmp_path, [NS(base=np.eye(4)) for _ in names], {}
    policy.previous = policy.checkpoint = None
    policy.recovering = False
    policy.tool_calls = policy.r1_seconds = policy.changed = 0
    from collections import Counter
    policy.skills, policy.responses = Counter(), Counter()
    policy.state = dict(step_id=1, arm_order=names, remaining_sim_steps=3500)
    policy.observe = lambda *args: None

    def predict(*args):
        seen.append("predict")
        assert args[-1] == skills
        return np.ones((50, len(names), 8)), {k: [{}] * 50 for k in names}, "29999"

    def ask(prompt, images, schema):
        req = json.loads(prompt)
        seen.append(req["operation"])
        reply = dict(request_id=req["request_id"], reason="continue")
        if req["operation"] == "ACT":
            decision = schema["properties"]["decision"]["properties"]
            assert decision["action_type"]["enum"] == ["call_r1"]
            assert all(v["type"] == "string" for v in decision["skills"]["properties"].values())
            reply.update(previous_outcome="progressing")
            for invalid in (dict(action_type="direct", points=[TCP * len(names)]),
                            dict(action_type="call_r1", skills=dict(skills, **{names[-1]: None}))):
                with pytest.raises(ValueError):
                    tool_schema.parse_act(req, dict(reply, decision=invalid))
            return dict(reply, decision=dict(action_type="call_r1", skills=skills))
        assert list(req["student_eef_trajectory"]) == names
        for k in names:
            assert len(req["student_eef_trajectory"][k]) == 50
            variants = schema["properties"]["arms"]["properties"][k]["anyOf"]
            assert {v["properties"]["mode"]["enum"][0] for v in variants} == {"student", "edit", "eef", "generate"}
        return dict(reply, steps=17, arms={k: dict(mode="student") for k in names}, assessment=assessment())

    policy.ask, policy.predict = ask, predict
    selected = policy.decide(None, NS(sd="off"), tmp_path, None, None, 500, 1)
    assert seen == ["ACT", "predict", "TOOL_REVIEW"]
    assert selected.shape == (17, len(names), 8)
