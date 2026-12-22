"""Episode-local position gate with GPT-selected precision and review deadlines."""
import numpy as np

CONTROLLER = "joint_semantic"
INITIAL = 18.0
BOUNDS = (0.0, 30.0)
HIGH_WEIGHT = 2.0
ETA = 0.5
CALLS_PER_STEP = 0.02
INSTRUCTIONS = """
In each action review (including a nested JOINT review), specify precision and
expected_horizon for EVERY arm. They apply AFTER the shared steps you approve now,
not to this reviewed action. R1 will reobserve and predict fresh actions under the
same instructions. Choose high for error-sensitive motion (contact, alignment,
handoff or coordinated support), low for tolerant travel or idle. Decide from
the scene and expected next motion, not the instruction name alone.
expected_horizon is an integer number of additional control ticks you authorize
without another GPT check. Use zero when the outcome needs immediate verification
or a skill change may be due after steps. Allow longer independent motion when clear,
including beyond 50 ticks if appropriate. Stop the authorization before the next
necessary visual check. The earliest arm deadline applies to the whole team.
Do not supply these fields on PLAN or when review is null.
"""


class SemanticGate:
    bounds = BOUNDS

    def __init__(self, names):
        self.names = names
        self.price = INITIAL
        self.precision = ["high"] * len(names)
        self.remaining = [0] * len(names)
        self.total_calls = 0
        self.total_steps = 0

    def reviewed(self, reply, remaining):
        actions = [reply["arms"][name] for name in self.names]
        levels = [a.get("precision") for a in actions]
        horizons = [a.get("expected_horizon") for a in actions]
        if any(p not in ("high", "low") for p in levels):
            raise ValueError("Choose high or low precision per arm")
        if any(type(h) is not int or not 0 <= h <= remaining for h in horizons):
            raise ValueError("Choose integer expected_horizon in 0..remaining_sim_steps per arm")
        self.precision = levels
        self.remaining = [min(h, remaining - reply["steps"]) for h in horizons]

    def gate(self, distance, force):
        # distance axes: draw, draw, control tick, arm. Each pair counts once.
        pairs = distance[np.triu_indices(len(distance), k=1)] * 1000.0
        spread = pairs.mean(axis=0)
        weights = np.array([HIGH_WEIGHT if p == "high" else 1.0 for p in self.precision])
        risk = (spread * weights).max(axis=1)
        above = np.flatnonzero(risk > self.price)
        safe = int(above[0]) if above.size else len(risk)
        deadline = min(self.remaining)
        release = 0 if force else min(safe, deadline)
        reason = force or ("horizon" if not deadline else "dispersion" if not safe else "consensus")
        # One real joint sample for all arms, chosen on the prefix that will run.
        cost = distance[:, :, :release or len(risk)].sum(axis=(1, 2, 3))
        return dict(draw=int(cost.argmin()), skip_steps=release, reason=reason,
                    arm_order=self.names, precision=self.precision, remaining_horizon=self.remaining,
                    lambda_before=self.price, limits_mm=(self.price / weights).tolist(),
                    position_mm=spread.tolist(), joint_risk=risk.tolist(), safe_prefix=safe)

    def record(self, executed, total_calls, autonomous):
        if autonomous:
            self.remaining = [h - executed for h in self.remaining]
        return dict(self._charge(executed, total_calls), remaining_horizon=self.remaining)

    def _charge(self, executed, total_calls):
        # Charge PLAN, JOINT, fresh REVIEW after switching and any invalid replies
        # once, only after env.step. Transport retries don't produce replies.
        calls = total_calls - self.total_calls
        before = self.price
        self.price = float(np.clip(before + ETA * (calls - CALLS_PER_STEP * executed), *self.bounds))
        self.total_calls = total_calls
        self.total_steps += executed
        return dict(lambda_before=before, lambda_after=self.price, calls=calls, precision=self.precision)

    def metrics(self):
        return dict(lambda_initial=INITIAL, lambda_bounds=self.bounds, lambda_final=self.price,
                    eta=ETA, high_weight=HIGH_WEIGHT, target_calls_per_100=100 * CALLS_PER_STEP,
                    calls_per_100=100 * self.total_calls / self.total_steps if self.total_steps else None)
