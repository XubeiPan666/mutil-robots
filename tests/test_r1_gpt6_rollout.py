"""Exercise the actual benchmark loop with a deterministic stand-in for physics."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.controller import Coordinator
from r1_gpt6.generate import GenerationController


@pytest.mark.parametrize("terminal, expected, limit, budget, reason", [
    ("terminated", True, 4000, 50, "success"),
    ("terminated", False, 4000, 50, "terminated"),
    ("truncated", False, 4000, 50, "truncated"),
    ("truncated", True, 7, 50, "success"),
    ("none", False, 7, 50, "max_sim_steps"),
    ("none", False, 4000, 2, "max_waypoints"),
    ("limit", False, 603, 603, "max_sim_steps"),
    ("correct", False, 5, 10, "max_sim_steps"),
    ("generate", False, 7, 60, "max_sim_steps"),
])
def test_official_loop_steps_two_arms_and_stops_on_episode_boundary(monkeypatch, tmp_path, terminal, expected, limit, budget, reason):
    root = Path(__file__).resolve().parents[1] / "third_party/future-robots-eval/RoboFactory"
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root))

    def stub(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    class Tensor(np.ndarray):
        def numpy(self):
            return np.asarray(self)

    q = np.zeros((1, 9)).view(Tensor)
    observation = {"agent": {name: {"qpos": q} for name in ("panda-0", "panda-1")}}
    both_actions = []

    class Env:
        action_space = None
        agent = SimpleNamespace(agents=[SimpleNamespace(robot=SimpleNamespace(pose=None))] * 2)
        control_freq = 20
        closed = False

        @property
        def unwrapped(self):
            return self

        def get_obs(self):
            return observation

        def reset(self, seed):
            return observation, {}

        def step(self, actions):
            both_actions.append(actions)
            if terminal == "correct":
                q[0, 0] += 0.001
            stop = len(both_actions) == 7
            assert len(both_actions) <= (limit if terminal == "limit" else 7)
            return (
                observation,
                0,
                stop and terminal == "terminated",
                (stop and terminal == "truncated") or len(both_actions) == self.limit,
                {"success": expected and stop},
            )

        def close(self):
            self.closed = True

    env = Env()
    def make(env_id, **kwargs):
        env.limit = kwargs["max_episode_steps"]
        assert env.limit == limit
        return env
    stub("gymnasium", make=make)
    stub("sapien")
    stub("mani_skill.envs.sapien_env", BaseEnv=Env)
    stub("utils.wrappers.record", RecordEpisodeMA=lambda env, *a, **k: env)

    def topp(path, *args, **kwargs):
        return None, np.repeat(path[-1:], 2, axis=0), None, None, None

    plan = SimpleNamespace(agent_num=2, gripper_state=[1, 1], planner=[SimpleNamespace(TOPP=topp)] * 2)
    stub("planner.motionplanner", PandaArmMotionPlanningSolver=lambda *a, **k: plan)
    stub("tasks")
    actions = np.tile(np.arange(16, dtype=float) / 100, (50, 1))
    actions[:, 7] = np.arange(50)
    actions[:, 15] = -np.arange(50)
    stub(
        "client",
        OpenPIClient=lambda url: SimpleNamespace(health_check=lambda: {}, infer=lambda example: {"actions": actions}),
    )
    script = root / "script/MACG/two_arms_stack_cube/eval_two_arms_stackcube.py"
    spec = importlib.util.spec_from_file_location("fixture_cube_evaluator", script)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    coordinator = Coordinator("prefix", None, tmp_path, 5, "indomain", 1000)
    monkeypatch.setattr(mod, "get_unified_model_input", lambda *a: {})
    if terminal == "generate":
        import json

        class Generate:
            def review_content(self, prompt, images, schema):
                request = json.loads(prompt)
                call = request["step_id"]
                assert "seed" not in request and "condition" not in request
                assert "student_eef_trajectory" not in request
                assert request["instructions"] == {"left": "Pick.", "right": "Wait."}
                assert schema["properties"]["points"]["maxItems"] == 50
                assert len(images) == (3 if call == 0 else 6)
                if call == 0:
                    assert request["previous"] is None
                else:
                    assert request["previous"]["execution"]["simulation_steps"] == 2
                row = [0.0] * 16
                row[3] = row[11] = row[7] = row[15] = 1.0
                return {"points": [row] * (1 if call == 0 else 50)}

        def fail_infer(*args):
            pytest.fail("R1 inference was attempted in generate mode")

        def generate_example(*args):
            camera = np.zeros((4, 4, 3), dtype=np.uint8)
            return dict(task="Pick. | Wait.", global_image=camera, image_agent0=camera, image_agent1=camera,
                        gripper_position_agent0=1, gripper_position_agent1=1)

        plan.env_agent = [None, None]
        arm_factory = lambda *args: SimpleNamespace(
            q=np.zeros(9), measured=np.eye(4), bounded_step=lambda target, joints: joints,
        )
        coordinator = GenerationController("generate", Generate(), tmp_path, 5, "indomain", 1000, arm_factory)
        monkeypatch.setattr(mod, "get_unified_model_answer", fail_infer)
        monkeypatch.setattr(mod, "get_unified_model_input", generate_example)
    if terminal == "correct":
        coordinator.corrections = {0: None}
        def resolve(index, measured):
            # Two native ticks per waypoint. Nothing beyond the early cutoff may be resolved.
            assert index < 3 and len(both_actions) == 2 * index
            assert measured[0][0] == pytest.approx(0.002 * index)
            actions[index, 0] = measured[0][0] + 0.01
        monkeypatch.setattr(coordinator, "resolve_waypoint", resolve)
    records = []
    if terminal != "generate":
        monkeypatch.setattr(coordinator, "record_execution", lambda *args: records.append(args))
    args = mod.Args(
        max_steps=budget,
        quiet=True,
        seed=1000,
        render_mode=None,
        record_dir=str(tmp_path),
        phase_config="script/MACG/two_arms_stack_cube/stack_cubes_indomain.yaml",
    )
    metrics = mod.main(args, hybrid=coordinator, waypoint_budget=budget, max_sim_steps=limit)
    sim_steps = limit if terminal == "limit" else min(7, limit, 2 * budget)
    waypoints = (sim_steps + 1) // 2
    assert env.closed and len(both_actions) == metrics["sim_steps"] == sim_steps
    assert metrics["end_reason"] == reason
    assert metrics["policy_waypoints"] == waypoints
    assert metrics["task_success"] is expected
    if terminal == "generate":
        assert metrics["gpt_calls"] == metrics["policy_steps"] == 2
        assert metrics["r1_predictions"] == 0
        assert not list(tmp_path.glob("decision_*/r1.npy"))
        assert np.load(tmp_path / "decision_0001" / "selected.npy").shape == (3, 16)
        return
    assert metrics["policy_steps"] == metrics["r1_predictions"] == (waypoints + 4) // 5
    assert sum(record[0] for record in records) == waypoints
    _, _, ended, last0, last1, grippers, success, _, _ = records[-1]
    assert ended and success is expected
    for side, uid, last in [("left", "panda-0", last0), ("right", "panda-1", last1)]:
        sent = [value for record in records for value in record[5][side]]
        assert sent == [command[uid][-1] for command in both_actions]
        np.testing.assert_array_equal(last, both_actions[-1][uid])
