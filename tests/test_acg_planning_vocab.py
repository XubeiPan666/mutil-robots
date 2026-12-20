"""Checks for the shared GPT-plan -> R1 -> GPT-review ACG entry point."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _constant(name):
    tree = ast.parse((ROOT / "r1_gpt6/controller.py").read_text(encoding="utf8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"missing {name}")


def test_every_acg_task_has_per_arm_atomic_choices():
    tasks = {"stack_bowls", "stack_cubes", "push_cubes", "place_burger_fries",
             "place_can_basket", "place_object_cabinet", "place_cube_in_bowl",
             "place_object_bowl_cabinet"}
    commands = _constant("ACG_COMMANDS")
    goals = _constant("TASK_GOALS")
    assert set(commands) == tasks
    assert set(goals) == tasks
    for choices in commands.values():
        assert set(choices) == {"left", "right"}
        assert all(choices[arm] for arm in choices)


def test_planning_guard_is_task_agnostic():
    source = (ROOT / "r1_gpt6/rollout.py").read_text(encoding="utf8")
    assert "currently supports place_object_bowl_cabinet only" not in source


def test_free_plan_does_not_require_a_phase_table():
    source = (ROOT / "r1_gpt6/controller.py").read_text(encoding="utf8")
    assert 'planning_mode="free" if self.free_planning else "phase_guided"' in source
    assert "do not follow a hidden" in source.lower()
