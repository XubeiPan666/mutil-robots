import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_gpt6.acg_tool import ACGTool, BowlPolicy, NAMES, RepeatedHold, task_spec
from r1_gpt6.controller import CAMERAS
from r1_gpt6.generate_batch import completed
from r1_gpt6.robofactory import hybrid
from r1_gpt6.tasks import TASKS


def test_all_conditions_have_stable_vocab_and_distinct_goals():
    assert sum(len(t.conditions) for t in TASKS.values()) == 23
    for task, spec in TASKS.items():
        cases = [task_spec(task, c) for c in spec.conditions]
        assert len(set(goal for goal, _, _ in cases)) == len(cases)
        for goal, guidance, vocab in cases:
            assert "[SUCCESS CONDITIONS]" in goal and "[ACTIONS AND ARM ROLES]" in goal
            assert "[OPERATION GUIDANCE]" in guidance and "[FAILURE RECOVERY]" in guidance
            assert vocab == cases[0][2] and list(vocab) == list(NAMES) and all(vocab.values())
    assert "green cube on the marked target" in task_spec("stack_cubes", "syncreorder")[0]
    with pytest.raises(ValueError):
        task_spec("place_object_bowl_cabinet", "sync")


def test_recovery_keeps_the_task_constraints():
    goal, guidance, _ = task_spec("place_can_basket", "sync")
    assert "concurrently" in goal and "Do not set it down" in guidance
    for variant in ("sync", "indomain"):
        goal, guidance, _ = task_spec("place_burger_fries", variant)
        assert ("concurrently" in goal) == (variant == "sync")
        assert "carton" in guidance and "burger first" in goal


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
        assert (req["task"], req["skill_guidance"]) == task_spec("stack_cubes", "sync")[:2]
        assert "oracle" not in prompt and "seed" not in req and "condition" not in req
        calls.append(req["operation"])
        assert len(images) == (3 if not commands else 6)
        reply = dict(request_id=req["request_id"], reason="move")
        if not commands:
            return dict(reply, previous_outcome="not_started", decision=dict(action_type="direct", points=[tcp*2]))
        if req["operation"] == "ACT":
            return dict(reply, previous_outcome="progressing", decision=dict(action_type="call_r1",
                        skills={NAMES[0]: None, NAMES[1]: "Pick up the green cube."}))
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
    assert commands[-1][NAMES[0]][0] == 0 and commands[-1][NAMES[1]][0] == 1


def test_no_r1_calls_does_not_mix_with_pure_gpt_results(tmp_path):
    episode = tmp_path / "attempt-1/episode"
    episode.mkdir(parents=True)
    (episode / "metrics.json").write_text(json.dumps(dict(task_success=False, r1_predictions=0, stage="tool_call")))
    assert completed(tmp_path) is None and completed(tmp_path, "tool_call")["task_success"] is False


def bowl_policy():
    solver = NS(planner=[None, None])
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9)), tcp=NS(pose=NS(p=np.zeros((1, 3)))))
    policy = BowlPolicy("stack_bowls", None, list(NAMES), solver, [agent, agent], .05, 4000,
                        dynamic=True, task_spec=task_spec("stack_bowls", "sync"))
    policy.arms = [NS(bounded_step=lambda goal, q: q)] * 2
    policy.points_started = 0
    policy.grip = [-1., 1.]
    policy.deferred = {}
    return policy


@pytest.mark.parametrize("distance, opens", [(.0, True), (.02, True), (.0393, False), (.2354, False)])
def test_generated_open_checks_actual_tcp_and_cuts_suffix(distance, opens):
    policy = bowl_policy()
    point = np.array([[distance, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 1, 0, 0, 0, 1.]])
    commands = list(policy._direct(np.stack([point, point])))
    assert len(commands) == (2 if opens else 1)
    assert commands[0][:, 7].tolist() == ([1., 1.] if opens else [-1., 1.])
    if not opens:
        assert policy.deferred[NAMES[0]]["distance_m"] == pytest.approx(distance)


def test_review_generate_protects_grip_but_student_is_unchanged():
    policy = bowl_policy()
    policy.modes = dict(zip(NAMES, ("generate", "student")))
    policy.corrections = {0: (policy.arms[0], [dict(position=np.array([.1, 0, 0]))])}
    target = np.ones((2, 8))
    policy.prepare_target(target, 0, np.zeros((2, 7)))
    assert target[0, 7] == -1
    np.testing.assert_array_equal(target[1], np.ones(8))


def test_one_settling_turn_then_replan_or_call_r1():
    policy = bowl_policy()
    policy.grip = [1., 1.]
    pose = dict(position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0])
    req = dict(request_id="r", choices=policy.options, current_eef=dict.fromkeys(NAMES, pose),
               step_id=14, max_points=50)
    point = [0, 0, 0, -1, 0, 0, 0, 1] * 2
    reply = dict(request_id="r", reason="hold", previous_outcome="progressing",
                 decision=dict(action_type="direct", points=[point]))
    policy.parse_act(req, reply)
    assert policy.settling
    req["replan"] = "recheck"
    with pytest.raises(RepeatedHold):
        policy.parse_act(req, reply)
    point[0] = .02
    policy.parse_act(req, reply)
    assert not policy.settling
    reply["decision"] = dict(action_type="call_r1", skills={NAMES[0]: "Pick up the bowl.", NAMES[1]: None})
    assert policy.parse_act(req, reply)[0] == {NAMES[0]: "Pick up the bowl."}


def test_repeated_holds_are_scored_without_replaying_the_same_command(monkeypatch, tmp_path):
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
        return dict(request_id=req["request_id"], reason="done", previous_outcome=(
            "not_started" if req["step_id"] == 0 else "progressing"),
            decision=dict(action_type="direct", points=[[0, 0, 0, 1, 0, 0, 0, 1]*2]))

    reviewer = NS(review_content=ask, rpc=NS(total=0, limits=None))
    env = NS(unwrapped=NS(control_freq=20), step=lambda _: ({}, 0, False, False, dict(success=False)))
    tool = ACGTool("stack_bowls", "sync", reviewer, None, "29999", tmp_path)
    metrics = tool.run(NS(seed=1000, status="", phase_config=""), env, planner, "bowl", None,
                       example, lambda *_: example, 10)
    assert "replan" in requests[1]
    assert metrics["sim_steps"] == 1 and metrics["gpt_calls"] == 4
    assert not metrics["task_success"] and metrics["end_reason"] == "repeated_hold"


def test_autonomous_direct_control_no_phase_or_proposals(monkeypatch, tmp_path):
    from r1_gpt6.acg_tool import PureGPT, basic_goal

    for task, spec in TASKS.items():
        assert len({basic_goal(task, c) for c in spec.conditions}) == len(spec.conditions)
    arm = NS(q=np.zeros(9), measured=np.eye(4), bounded_step=lambda goal, q: q)
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    monkeypatch.setitem(sys.modules, "script.MACG.eval_common.eval_hooks",
                        NS(sample_progress=lambda *_: None, finalize_episode_metrics=lambda _, **kw: kw))
    agent = NS(robot=NS(get_qpos=lambda: np.zeros(9)))
    planner = NS(planner=[None, None], env_agent=[agent, agent])
    example = dict.fromkeys(CAMERAS, np.zeros((4, 4, 3), dtype=np.uint8))
    example.update(task="oracle", object_pose="oracle")
    rpc = NS(total={}, limits=None)
    commands = []

    def review(prompt, images, schema):
        req = json.loads(prompt)
        i = req["step_id"]
        assert "oracle" not in prompt
        assert not {"choices", "skill_guidance", "current_phase", "instructions", "proposal"} & req.keys()
        assert len(images) == (3 if i == 0 else 6)
        assert req["max_points"] == schema["properties"]["points"]["maxItems"] == (50 if i == 0 else 1)
        if i:
            assert req["previous"]["execution"]["stop"] == 50
        rpc.total = dict(totalTokens=100 * (i + 1))
        return dict(points=[[0, 0, 0, 1, 0, 0, 0, 1] * 2] * req["max_points"])

    def step(cmd):
        commands.append(cmd)
        return {}, 0, False, len(commands) == 51, dict(success=len(commands) == 51)

    episode = tmp_path / "attempt-1/episode"
    episode.mkdir(parents=True)
    policy = PureGPT("stack_bowls", "sync", NS(review_content=review, rpc=rpc), None, None, episode)
    result = policy.run(NS(seed=1000, status="", phase_config=""), NS(unwrapped=NS(control_freq=20), step=step),
                        planner, "bowl", None, example, lambda *_: example, 51)
    assert result["task_success"] and result["policy_waypoints"] == 51
    assert result["r1_predictions"] == result["tool_calls"] == 0
    assert result["gpt_calls"] == 2 and result["tokens"]["totalTokens"] == 200
    assert json.loads((episode / "decision_0000/usage.json").read_text())["total"]["totalTokens"] == 100
    (episode / "metrics.json").write_text(json.dumps(result))
    assert completed(tmp_path, "pure_gpt") == result
    assert completed(tmp_path) is None and completed(tmp_path, "tool_call") is None
