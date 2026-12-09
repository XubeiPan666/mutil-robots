"""Clean ACG-Bench task and condition mappings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    scene: str
    evaluator: str
    conditions: tuple[str, ...]
    swap_status: bool = False

    def status(self, condition):
        if not self.swap_status:
            return self.scene
        return self.scene + ("_21" if condition in ("reorder", "syncreorder") else "_12")


ALL_ORDERS = ("indomain", "reorder", "sync", "syncreorder")
REFERENCE_AND_SYNC = ("indomain", "sync")
TASKS = {
    "stack_bowls": Task("two_arms_stack_bowl", "eval_stackbowl", ALL_ORDERS, True),
    "stack_cubes": Task("two_arms_stack_cube", "eval_two_arms_stackcube", ALL_ORDERS, True),
    "push_cubes": Task("two_arms_push_cube", "eval_two_arms_pushcube", ALL_ORDERS, True),
    "place_burger_fries": Task("two_arms_place_burger_fries", "eval_place_burger_fries", ALL_ORDERS, True),
    "place_can_basket": Task("two_arms_place_can_basket", "eval_place_can_basket", REFERENCE_AND_SYNC),
    "place_object_cabinet": Task("two_arms_place_object_cabinet", "eval_place_object_cabinet", REFERENCE_AND_SYNC),
    "place_cube_in_bowl": Task("two_arms_place_cube_in_bowl", "eval_place_cube_in_bowl", REFERENCE_AND_SYNC),
    "place_object_bowl_cabinet": Task("two_arms_place_object_bowl_cabinet", "eval_place_object_bowl_cabinet", ("indomain",)),
}
