import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_gpt6.acg_tool import ACGTool, NAMES, task_spec
from r1_gpt6.controller import CAMERAS
from r1_gpt6.generate_batch import completed
from r1_gpt6.robofactory import hybrid
from r1_gpt6.tasks import TASKS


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
