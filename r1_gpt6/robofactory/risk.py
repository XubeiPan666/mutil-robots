"""Risk signals derived only from prior GPT reviews, R1 candidates and robot proprioception."""
import numpy as np

CONTROLLER = "joint_risk"
COMMAND_DELTA = .25
TIGHT_M = .015
TIGHT_RAD = .10
TIGHT_STEPS = 15
INSTRUCTIONS = """
In every action review (including a nested JOINT review), set precision per arm for the
NEXT segment AFTER this execution. Use high for approaching contact, grasp, release,
handoff, transport with an object, lifting, supporting, alignment, pressing, or uncertain
outcomes. Use low only for clear free-space travel, retreat or empty idle. An open
gripper can support an object. A gripper alert may have cut the previous movement
short. Verify visually before retrying; neither finger width nor the alert proves grasp
or loss. A deliberate empty closure can be valid. No precision field in PLAN.
"""


class Risk:
    def __init__(self, names):
        self.names = names
        self.precision = ["high"] * len(names)
        self.alert = None
        self.interruptions = 0
        self.history = [[] for _ in names]
        self.holding = np.zeros(len(names), dtype=bool)
        self.reported = np.zeros(len(names), dtype=bool)

    def reviewed(self, reply):
        levels = [reply["arms"][k]["precision"] for k in self.names]
        if any(level not in ("high", "low") for level in levels):
            raise ValueError("Choose high or low precision for each arm")
        self.precision = levels
        self.alert = None

    def carry(self, result):
        # Preserve locally raised precision on a skipped segment until the next review.
        for i, high in enumerate(result["risk"]["high"][result["skip_steps"] - 1]):
            if high:
                self.precision[i] = "high"

    def monitor(self, commands, widths):
        # Observe the actual aperture under sustained closure. A stable gap is
        # only a proxy for holding. Re-arm after opening, not every closed tick.
        events = {}
        for i, (command, width) in enumerate(zip(commands, widths)):
            history = self.history[i]
            if command > -.75:
                history.clear()
                self.holding[i] = False
                if command >= 0:
                    self.reported[i] = False
                continue
            history.append(float(width))
            del history[:-3]
            if len(history) < 3 or self.reported[i]:
                continue
            if max(history) <= .002:
                events[self.names[i]] = "possible_slip" if self.holding[i] else "possible_empty_close"
                self.reported[i] = True
                self.holding[i] = False
            elif min(history) >= .005 and max(history) - min(history) <= .002:
                self.holding[i] = True
        if events:
            self.alert = events
            self.interruptions += 1
        return events

    def limits(self, samples, last, distance, angle, skips, free_m, free_rad):
        # [tick, arm]. A local signal can only tighten GPT's precision setting.
        delta = np.abs(samples[..., 7].clip(-1, 1) - np.asarray(last)).max(axis=0)
        change = np.maximum.accumulate(delta >= COMMAND_DELTA, axis=0)
        high = change | self.holding | (np.asarray(self.precision) == "high")
        too_far = distance.max(axis=(0, 1)) > np.where(high, TIGHT_M, free_m)
        too_rotated = angle.max(axis=(0, 1)) > np.where(high, TIGHT_RAD, free_rad)
        # Stop before a high-risk tick if a skip has already been used.
        cap = high & ((np.arange(len(samples[0]))[:, None] >= TIGHT_STEPS) | (skips >= 1))
        blocked = (too_far | too_rotated | cap).any(axis=1)
        detail = dict(precision=dict(zip(self.names, self.precision)), holding=self.holding.tolist(),
                      high=high.tolist(), command_delta=delta.tolist(), change_threshold=COMMAND_DELTA,
                      tight_m=TIGHT_M, tight_rad=TIGHT_RAD, tight_steps=TIGHT_STEPS,
                      high_skip_limit=1, alert=self.alert)
        return blocked, cap.any(axis=1), detail
