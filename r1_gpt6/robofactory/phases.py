"""R1 instruction switching. Only measured proprioception and issued commands enter update."""
import json
from pathlib import Path

import numpy as np

from .tasks import TASKS

PLAN = json.loads(Path(__file__).with_name("atomic_plan.json").read_text(encoding="utf8"))

# One gate per non-final phase. Each gate lists the arms that must agree.
# close checks motion only, grip also requires residual jaw width (metres).
GATES = {
    "PickMeat": [("grip", [0])],
    "StackCube": [("grip", [0])],
    "StrikeCube": [("grip", [0]), ("move", [0]), ("aim", [0]), ("strike", [0])],
    "LiftBarrier": [("move", [0, 1]), ("close", [0, 1]), ("move", [0, 1])],
    "PlaceFood": [("close", [0, 1]), ("move", [0, 1]), ("open", [0])],
    "CameraAlignment": [("move", [0, 1]), ("grip", [2])],
    "TakePhoto": [("move", [0, 1]), ("grip", [2]), ("move", [0, 1, 2]),
                  ("close", [3]), ("move", [3])],
    "PassShoe": [("grip", [0]), ("open", [0]), ("move", [0]), ("grip", [1])],
    "LongPipelineDelivery": [(event, [i]) for i in (3, 2, 1, 0) for event in ("grip", "open", "move")][:-1],
    "TwoRobotsStackCube": [("grip", [0, 1]), ("move", [0, 1]), ("open", [0]), ("move", [0])],
    "ThreeRobotsStackCube": [("grip", [0, 1, 2]), ("move", [0, 1, 2]),
                             ("open", [0]), ("move", [0]), ("open", [1]), ("move", [1]), ("open", [2])],
}


class Controller:
    def __init__(self, task, initial):
        self.task = task
        self.index = self.elapsed = self.streak = 0
        self.origin = initial.copy()
        self.previous = initial.copy()
        if initial.shape != (TASKS[task][0], 8) or len(GATES[task]) + 1 != len(PLAN[task]):
            raise ValueError("Bad initial arm layout or phase table")

    @property
    def phase(self):
        return PLAN[self.task][self.index]

    def update(self, state, grip):
        """Called after each executed action. Replan immediately on a transition."""
        if self.index == len(GATES[self.task]):
            return None
        self.elapsed += 1
        event, ids = GATES[self.task][self.index]
        width = state[ids, 7]
        command = grip[ids]
        duration = self.phase["duration"]
        if event in ("move", "strike", "aim"):
            travel = np.linalg.norm(state[ids, :7] - self.origin[ids, :7], axis=1)
            ready = self.elapsed >= duration and np.all(travel > (.025 if event == "strike" else .10))
            if event == "aim":
                # Approach length varies with the hammer start. Detect the pause
                # before the short downswing instead of waiting a fixed duration.
                speed = np.linalg.norm(state[ids, :7] - self.previous[ids, :7], axis=1)
                ready = (self.elapsed >= duration * .5 and np.all(travel > .10)
                         and (np.all(speed < .004) or self.elapsed >= duration * 1.5))
        elif event == "open":
            ready = np.all((command > .6) & (width > .064))
        else:
            # Barrier and lid demos can close completely. A closed jaw alone
            # cannot prove a grasp. Empty closures on cubes must not advance.
            lower = .008 if event == "grip" else -.005
            ready = np.all((command < -.6) & (width > lower) & (width < .065))
        self.previous = state.copy()
        self.streak = self.streak + 1 if ready else 0
        if self.streak < (1 if event in ("move", "strike", "aim") else 2):
            return None
        self.index += 1
        self.elapsed = self.streak = 0
        self.origin = state.copy()
        return event
