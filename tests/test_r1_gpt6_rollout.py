"""Exercise the actual benchmark loop with a deterministic stand-in for physics."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.controller import Coordinator


@pytest.mark.parametrize("terminal, expected", [("terminated", True), ("truncated", False)])
def test_official_loop_steps_two_arms_and_stops_on_episode_boundary(monkeypatch, tmp_path, terminal, expected):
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
            stop = len(both_actions) == 7
            assert len(both_actions) <= 7
            return (
                observation,
                0,
                stop and terminal == "terminated",
                stop and terminal == "truncated",
                {"success": expected and stop},
            )

        def close(self):
            self.closed = True

    env = Env()
    stub("gymnasium", make=lambda *args, **kw: env)
    stub("sapien")
    stub("mani_skill.envs.sapien_env", BaseEnv=Env)
    stub("utils.wrappers.record", RecordEpisodeMA=lambda env, *a, **k: env)

    def topp(path, *args, **kwargs):
        return None, path[-1:], None, None, None

    plan = SimpleNamespace(agent_num=2, gripper_state=[1, 1], planner=[SimpleNamespace(TOPP=topp)] * 2)
    stub("planner.motionplanner", PandaArmMotionPlanningSolver=lambda *a, **k: plan)
    stub("tasks")
    actions = np.tile(np.arange(16, dtype=float) / 100, (50, 1))
    stub(
        "client",
        OpenPIClient=lambda url: SimpleNamespace(health_check=lambda: {}, infer=lambda example: {"actions": actions}),
    )
    script = root / "script/MACG/two_arms_stack_cube/eval_two_arms_stackcube.py"
    spec = importlib.util.spec_from_file_location("fixture_cube_evaluator", script)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "get_unified_model_input", lambda *a: {})
    coordinator = Coordinator("prefix", None, tmp_path, 5, "indomain", 1000)
    args = mod.Args(
        quiet=True,
        seed=1000,
        render_mode=None,
        record_dir=str(tmp_path),
        phase_config="script/MACG/two_arms_stack_cube/stack_cubes_indomain.yaml",
    )
    metrics = mod.main(args, hybrid=coordinator, waypoint_budget=50)
    assert env.closed and len(both_actions) == 7
    assert metrics["task_success"] is expected and metrics["policy_steps"] == 2
    for cmd in both_actions:
        np.testing.assert_array_equal(cmd["panda-0"], actions[0, :8])
        np.testing.assert_array_equal(cmd["panda-1"], actions[0, 8:])
