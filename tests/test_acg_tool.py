import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_gpt6.acg_tool import ACGTool, NAMES, PairedPolicy, task_spec
from r1_gpt6.controller import CAMERAS
from r1_gpt6.generate_batch import completed
from r1_gpt6.robofactory import hybrid
from r1_gpt6.tasks import TASKS


def manual_routes():
    return {name: dict(route="uncovered", skill=None, subgoal="inspect", reason="need a side view")
            for name in NAMES}


def test_all_conditions_have_stable_vocab_and_distinct_goals():
    assert sum(len(t.conditions) for t in TASKS.values()) == 23
    for task, spec in TASKS.items():
        cases = [task_spec(task, c) for c in spec.conditions]
        assert len(set(goal for goal, _, _ in cases)) == len(cases)
        for _, _, vocab in cases:
            assert vocab == cases[0][2] and list(vocab) == list(NAMES) and all(vocab.values())
    assert "green cube on the marked target" in task_spec("stack_cubes", "syncreorder")[0]
    with pytest.raises(ValueError):
        task_spec("place_object_bowl_cabinet", "sync")


def test_direct_then_one_arm_review_on_last_tick(monkeypatch, tmp_path):
    calls, commands = [], []
    arm = NS(q=np.zeros(9), measured=np.eye(4), base=np.eye(4), preview=lambda path: path.tolist(),
             bounded_step=lambda goal, q: q)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    monkeypatch.setitem(sys.modules, "script.MACG.eval_common.eval_hooks",
                        NS(sample_progress=lambda *_: None, finalize_episode_metrics=lambda _, **kw: kw))
    monkeypatch.setitem(sys.modules, "r1_gpt6.execution", NS(waypoint_commands=lambda p, q, t: [t, t]))
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9)))
    planner = NS(planner=[None, None], env_agent=[agent, agent])
    tcp = [0, 0, 0, 1, 0, 0, 0, 1]
    example = dict.fromkeys(CAMERAS, np.zeros((4, 4, 3), dtype=np.uint8))
    example.update(task="oracle", joint_position_agent0=np.zeros(7), joint_position_agent1=np.zeros(7),
                   gripper_position_agent0=1, gripper_position_agent1=1, object_pose="oracle")

    def infer(data):
        assert len(commands) == 1 and "oracle" not in str(data)
        assert data["task"] == "Wait for the other robot. | Pick up the green cube."
        calls.append("R1")
        return dict(actions=np.ones((50, 16)))

    def review(prompt, images, schema):
        req = json.loads(prompt)
        assert "oracle" not in prompt and "seed" not in req and "condition" not in req
        calls.append(req["operation"])
        assert len(images) == (3 if not commands else 6)
        reply = dict(request_id=req["request_id"], reason="move")
        if not commands:
            return dict(reply, previous_outcome="not_started", visual_evidence="occluded",
                        routing=manual_routes(), decision=dict(action_type="direct", points=[tcp*2]))
        if req["operation"] == "ACT":
            routing = manual_routes()
            routing[NAMES[1]] = dict(route="r1", skill="Pick up the green cube.", subgoal="pick", reason="clear")
            return dict(reply, previous_outcome="progressing", visual_evidence="green cube visible",
                        routing=routing, decision=dict(action_type="call_r1"))
        assert req["routing"][NAMES[1]]["skill"] == "Pick up the green cube."
        assert req["prefix_cap"] == 1 and list(req["student_eef_trajectory"]) == [NAMES[1]]
        assert len(req["student_eef_trajectory"][NAMES[1]]) == 50
        assessment = dict(task_progress=dict(verified_completed=[], currently_attempting="pick", remaining=[]),
                          current_subgoal="pick", execution_status="progressing", execution_evidence="moving",
                          expected_next_intent="grasp", predicted_next_intent="grasp", intent_status="aligned",
                          intent_evidence="closing")
        return dict(reply, steps=1, assessment=assessment,
                    arms={NAMES[0]: dict(mode="generate", points=[dict(until_step=1, tcp=tcp)]),
                          NAMES[1]: dict(mode="student")})

    def step(cmd):
        commands.append(cmd)
        return {}, 0, False, len(commands) == 2, dict(success=len(commands) == 2)

    reviewer = NS(review_content=review, rpc=NS(total=10, limits=None))
    tool = ACGTool("stack_cubes", "sync", reviewer, NS(infer=infer), "29999", tmp_path)
    metrics = tool.run(NS(seed=1000, status="", phase_config=""), NS(unwrapped=NS(control_freq=20), step=step),
                       planner, "cube", None, example, lambda *_: example, 2)
    assert calls == ["ACT", "ACT", "R1", "TOOL_REVIEW"]
    assert metrics["sim_steps"] == 2 and metrics["task_success"]
    assert metrics["gpt_calls"] == 3 and metrics["tool_calls"] == 1
    assert metrics["arm_routes"] == {"uncovered": 3, "r1": 1}
    assert commands[-1][NAMES[0]][0] == 0 and commands[-1][NAMES[1]][0] == 1


def test_no_r1_calls_does_not_mix_with_pure_gpt_results(tmp_path):
    episode = tmp_path / "attempt-1/episode"
    episode.mkdir(parents=True)
    (episode / "metrics.json").write_text(json.dumps(dict(task_success=False, r1_predictions=0, stage="tool_call")))
    assert completed(tmp_path) is None and completed(tmp_path, "tool_call")["task_success"] is False


def bowl_policy():
    solver = NS(planner=[None, None])
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9)), tcp=NS(pose=NS(p=np.zeros((1, 3)))))
    policy = PairedPolicy("stack_bowls", None, list(NAMES), solver, [agent, agent], .05, 4000,
                        dynamic=True, task_spec=task_spec("stack_bowls", "sync"))
    policy.arms = [NS(bounded_step=lambda goal, q: q)] * 2
    policy.points_started = 0
    policy.last_grip = [-1., 1.]
    return policy


@pytest.mark.parametrize("route", ["direct", "call_r1"])
def test_bowl_regrasp_opens_then_closes_even_with_tracking_lag(route, monkeypatch):
    policy = bowl_policy()
    monkeypatch.setitem(sys.modules, "r1_gpt6.execution", NS(waypoint_commands=lambda p, q, t: [t]))
    policy.route = route
    point = np.array([[.035, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 1, 0, 0, 0, 1.]])
    points = np.stack([point, point])
    points[1, 0, 7] = -1
    if route == "direct":
        selected = policy._direct(points)
    else:
        policy.modes = dict(zip(NAMES, ("generate", "student")))
        policy.corrections = {0: (policy.arms[0], [dict(position=row[0, :3]) for row in points])}
        selected = np.zeros_like(points)
        selected[:, :, 7] = points[:, :, 7]
    commands = list(policy.control_ticks(selected))
    assert [cmd[:, 7].tolist() for cmd in commands] == [[1., 1.], [-1., 1.]]
    assert policy.points_started == 2


def test_repeated_holds_use_normal_episode_budget(monkeypatch, tmp_path):
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9)))
    planner = NS(planner=[None, None], env_agent=[agent, agent])
    arm = NS(q=np.ones(9), measured=np.eye(4), base=np.eye(4), bounded_step=lambda goal, q: q)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    monkeypatch.setitem(sys.modules, "script.MACG.eval_common.eval_hooks",
                        NS(sample_progress=lambda *_: None, finalize_episode_metrics=lambda _, **kw: kw))
    monkeypatch.setitem(sys.modules, "r1_gpt6.execution", NS(waypoint_commands=None))
    example = dict.fromkeys(CAMERAS, np.zeros((4, 4, 3), dtype=np.uint8))
    requests = []

    def ask(prompt, images, schema):
        if images:
            requests.append(json.loads(prompt))
        req = requests[-1]
        assert "object_pose" not in req and "info" not in req
        return dict(request_id=req["request_id"], reason="hold", visual_evidence="tray occluded",
                    routing=manual_routes(), previous_outcome="not_started" if req["step_id"] == 0 else "progressing",
                    decision=dict(action_type="direct", points=[[0, 0, 0, 1, 0, 0, 0, 1]*2]))

    reviewer = NS(review_content=ask, rpc=NS(total=0, limits=None))
    env = NS(unwrapped=NS(control_freq=20), step=lambda _: ({}, 0, False, False, dict(success=False)))
    tool = ACGTool("stack_bowls", "sync", reviewer, None, "29999", tmp_path)
    metrics = tool.run(NS(seed=1000, status="", phase_config=""), env, planner, "bowl", None,
                       example, lambda *_: example, 3)
    assert len(requests) == metrics["gpt_calls"] == metrics["sim_steps"] == 3
    assert metrics["end_reason"] == "max_sim_steps" and not metrics["task_success"]
    assert all("replan" not in req for req in requests)


def test_native_phase_uses_executed_waypoints_and_only_asks_for_review(monkeypatch, tmp_path):
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9)))
    planner = NS(planner=[None, None], env_agent=[agent, agent])
    arm = NS(q=np.zeros(9), measured=np.eye(4), base=np.eye(4), preview=lambda path: path.tolist())
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    monkeypatch.setitem(sys.modules, "script.MACG.eval_common.eval_hooks",
                        NS(sample_progress=lambda *_: None, finalize_episode_metrics=lambda _, **kw: kw))
    monkeypatch.setitem(sys.modules, "r1_gpt6.execution", NS(waypoint_commands=lambda p, q, t: [t, t]))
    obs = dict.fromkeys(CAMERAS, np.zeros((4, 4, 3), dtype=np.uint8))
    for i in range(2):
        obs[f"joint_position_agent{i}"] = np.zeros(7)
        obs[f"gripper_position_agent{i}"] = 1
    issued, prompts, transitions = [], [], []
    phases = {1: "Pick up the blue cube. | Wait.", 2: "Place it. | Wait."}

    def infer(data):
        prompts.append(data["task"])
        return dict(actions=np.ones((50, 16)))

    def review(prompt, images, schema):
        req = json.loads(prompt)
        assert req["operation"] == "TOOL_REVIEW" and "routing" not in req
        assert "oracle" not in prompt and "phase" not in req
        assert " | ".join(req["instructions"].values()) == prompts[-1]
        assert all(len(req["student_eef_trajectory"][k]) == 50 for k in NAMES)
        assert len(images) == (3 if not issued else 6)
        assessment = dict(task_progress=dict(verified_completed=[], currently_attempting="move", remaining=[]),
                          current_subgoal="move", execution_status="progressing" if issued else "not_started",
                          execution_evidence="ready", expected_next_intent="move", predicted_next_intent="move",
                          intent_status="aligned", intent_evidence="approach")
        return dict(request_id=req["request_id"], reason="aligned", steps=[20, 30, 1][req["step_id"]],
                    assessment=assessment, arms={name: dict(mode="student") for name in NAMES})

    def update(observation, info, chunks):
        assert info["oracle"] and observation is obs
        transitions.append((len(issued), chunks))
        return 2

    def step(action):
        issued.append(action)
        return obs, 0, False, False, dict(success=len(issued) == 102, oracle=True)

    reviewer = NS(review_content=review, rpc=NS(total=12, limits=None))
    tool = ACGTool("stack_cubes", "indomain", reviewer, NS(infer=infer), "29999", tmp_path, scheduler="acg")
    metrics = tool.run(NS(seed=1000, status="", phase_config=""), NS(unwrapped=NS(control_freq=20), step=step),
                       planner, "cube", None, obs, lambda *_: obs, 102, phase=1, phases=phases,
                       update_phase=update, build_prompt=lambda phase, table: table[phase])
    assert transitions == [(100, 1)]
    assert prompts == [phases[1], phases[1], phases[2]]
    assert metrics["gpt_calls"] == metrics["gpt_reviews"] == metrics["r1_predictions"] == 3
    assert metrics["scheduler"] == "acg" and metrics["task_success"]
    assert not list(tmp_path.glob("decision_*/act.json"))
    assert json.loads((tmp_path / "decision_0002/phase.json").read_text())["phase"] == 2
