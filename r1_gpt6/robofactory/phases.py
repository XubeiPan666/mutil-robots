"""R1 instruction switching. Only measured proprioception and issued commands enter update."""
import json
import os
from pathlib import Path

import numpy as np

from .tasks import TASKS
from .serve_r1 import CONFIG, SKILL_V3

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


def v3_gates(v2_gates):
    # V3 merges approach, grasp and the first upward path. Camera arms
    # still start lifting when the meat arm closes, with open grippers.
    gates = dict(v2_gates)
    for task in ("PassShoe", "LongPipelineDelivery", "StackCube"):
        gates[task] = [("pickup" if event == "grip" else event, ids) for event, ids in gates[task]]
    gates["PickMeat"] = []
    gates["StrikeCube"] = [("pickup", [0]), ("aim", [0]), ("strike", [0])]
    gates["LiftBarrier"] = [("pickup", [0, 1])]
    gates["PlaceFood"] = [("pickup", [0, 1]), ("open", [0])]
    for task in ("TwoRobotsStackCube", "ThreeRobotsStackCube"):
        gates[task] = [("pickup", v2_gates[task][0][1]), *v2_gates[task][2:]]
    return gates


if CONFIG == SKILL_V3:
    directory = Path(os.environ["PROJECT_WS"]) / "datasets/robofactory_r1_instructions_atomic_v3"
    PLAN = json.loads((directory / "atomic_plan.json").read_text(encoding="utf8"))
    GATES = v3_gates(GATES)


class Controller:
    def __init__(self, task, initial):
        self.task = task
        self.pickup_start = None
        self.index = self.elapsed = self.streak = 0
        self.origin = initial.copy()
        self.previous = initial.copy()
        if initial.shape != (TASKS[task][0], 8) or len(GATES[task]) + 1 != len(PLAN[task]):
            raise ValueError("Bad initial arm layout or phase table")

    @property
    def phase(self):
        return PLAN[self.task][self.index]

    def _pickup_ready(self, state, grip, ids):
        # The measured width of a closed barrier/lid grasp may be zero.
        width = state[ids, 7]
        lower = -.005 if self.task in ("LiftBarrier", "PlaceFood") else .008
        grasp = np.all((grip[ids] < -.6) & (width > lower) & (width < .065))
        if not grasp:
            self.pickup_start = None
            return False
        if self.pickup_start is None:
            self.pickup_start = state[ids, :7].copy()
        lifted = np.all(np.linalg.norm(state[ids, :7] - self.pickup_start, axis=1) > .025)
        return lifted and self.elapsed >= self.phase["duration"]

    def update(self, state, grip):
        """Called after each executed action. Replan immediately on a transition."""
        if self.index == len(GATES[self.task]):
            return None
        self.elapsed += 1
        event, ids = GATES[self.task][self.index]
        width = state[ids, 7]
        command = grip[ids]
        duration = self.phase["duration"]
        if event == "pickup":
            ready = self._pickup_ready(state, grip, ids)
        elif event in ("move", "strike", "aim"):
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
        self.pickup_start = None
        self.elapsed = self.streak = 0
        self.origin = state.copy()
        return event


class ACGController(Controller):
    """ACG-style open/close events, synchronized across the active arms.

    A closed hand is a phase cue, not a successful grasp. No simulator info
    or object state is accepted. Motion-only phases use joint settling.
    """

    def __init__(self, task, initial):
        super().__init__(task, initial)
        self.closed = initial[:, 7] < .060
        self.evidence = np.zeros(len(initial), dtype=int)
        # An arm can finish closing while peers are still moving (camera
        # tasks). Remember its last edge until reversed or consumed.
        self.edge = np.zeros(len(initial), dtype=int)

    def update(self, state, grip):
        if self.index == len(GATES[self.task]):
            return None
        self.elapsed += 1
        event, ids = GATES[self.task][self.index]
        width = state[:, 7]
        # Separate thresholds provide hysteresis. The shoe can keep the
        # fingers about 54 mm apart. Width is the sum of both finger joints.
        previous_closed = self.closed.copy()
        self.closed[width < .060] = True
        self.closed[width > .062] = False
        self.edge[self.closed & ~previous_closed] = 1
        self.edge[~self.closed & previous_closed] = -1
        if event == "pickup":
            ready = self._pickup_ready(state, grip, ids)
            trigger = "pickup_motion"
        elif event in ("grip", "close", "open"):
            opening = event == "open"
            at_target = ~self.closed if opening else self.closed
            armed = self.edge == (-1 if opening else 1)
            direction = grip > .4 if opening else grip < -.6
            self.evidence = np.where(armed & at_target & direction, self.evidence + 1, 0)
            # Keep an early arm's event while it stays closed and the others
            # catch up. An arm that reopens must qualify again.
            ready = np.all(self.evidence[ids] >= 2)
            trigger = "opened" if opening else "closed"
        else:
            travel = np.linalg.norm(state[ids, :7] - self.origin[ids, :7], axis=1)
            speed = np.linalg.norm(state[ids, :7] - self.previous[ids, :7], axis=1)
            moved = np.all(travel > (.025 if event == "strike" else .10))
            duration = self.phase["duration"]
            self.streak = self.streak + 1 if moved and np.all(speed < .004) else 0
            settled = self.streak >= 2 and self.elapsed >= .5 * duration
            ready = settled or (moved and self.elapsed >= 1.5 * duration)
            trigger = "settled" if settled else "motion_duration"
        self.previous = state.copy()
        if not ready:
            return None
        self.index += 1
        self.pickup_start = None
        self.elapsed = self.streak = 0
        self.origin = state.copy()
        if event in ("grip", "close", "open", "pickup"):
            self.edge[ids] = 0
        self.evidence.fill(0)
        return trigger


CONTROLLERS = {"legacy": Controller, "acg": ACGController}
