"""Compare independent R1 draws and overlapping predictions at the same control ticks."""
import numpy as np

from .semantic import HIGH_WEIGHT, SemanticGate

CONTROLLER = "joint_temporal"
MIN_OVERLAP = 8
DRIFT_WEIGHT = 0.7
PRICE_SCALE = 0.8
AGE_MM = 0.36
INSTRUCTIONS = """
For EVERY arm in each action review (including a nested JOINT review), choose precision
for motion AFTER the shared steps you approve. Choose high for error-sensitive motion
(contact, alignment, handoff or coordinated support), low for tolerant travel or idle.
Use the scene and expected next motion. R1 may execute a short prefix of a fresh
prediction under the same skills if its positions agree across draws and observations.
Do not supply precision on PLAN or when review is null.
"""


class TemporalGate(SemanticGate):
    bounds = (0.0, 20.0)

    def __init__(self, names):
        super().__init__(names)
        self.tail = None
        self.pending = None
        self.age = 0

    def reviewed(self, reply, remaining):
        levels = [reply["arms"][name].get("precision") for name in self.names]
        if any(p not in ("high", "low") for p in levels):
            raise ValueError("Choose high or low precision per arm")
        self.precision = levels

    def screen(self, spread, gap, force=None):
        """Inputs are per-tick, per-arm positional disagreements in mm."""
        weights = np.array([HIGH_WEIGHT if p == "high" else 1.0 for p in self.precision])
        n = len(gap)
        within = (spread[:n] * weights).max(axis=1)
        drift = (gap * weights).mean(axis=1)
        risk = np.maximum(within, DRIFT_WEIGHT * drift) + AGE_MM * (self.age + np.arange(n))
        threshold = PRICE_SCALE * self.price
        above = np.flatnonzero(~np.isfinite(risk) | (risk > threshold))
        safe = int(above[0]) if above.size else n
        reason = force or ("short_overlap" if n < MIN_OVERLAP else
                           "dispersion" if safe < MIN_OVERLAP else "consensus")
        release = (safe + 1) // 2 if not force and safe >= MIN_OVERLAP else 0
        return dict(skip_steps=release, reason=reason, safe_prefix=safe, overlap=n,
                    arm_order=self.names, precision=self.precision, age=self.age,
                    lambda_before=self.price, threshold_mm=threshold, position_mm=spread.tolist(),
                    drift_mm=gap.tolist(), joint_risk=risk.tolist())

    def gate_positions(self, distance, positions, force):
        pairs = distance[np.triu_indices(len(distance), k=1)]
        spread = pairs.mean(axis=0) * 1000
        draw = int(distance.sum(axis=(1, 2, 3)).argmin())
        # A rejected proposal is replaced on the same observation before record().
        self.pending = positions[draw].copy()
        n = 0 if self.tail is None or force else min(len(self.tail), len(spread))
        gap = np.empty((0, len(self.names)))
        if n:
            gap = np.linalg.norm(positions[:, :n] - self.tail[:n], axis=-1).mean(axis=0) * 1000
        return dict(self.screen(spread, gap, force), draw=draw)

    def record(self, executed, total_calls, autonomous):
        if self.pending is None or not 0 < executed <= len(self.pending):
            raise ValueError("Missing proposal or invalid executed length")
        self.tail = self.pending[executed:]
        self.pending = None
        self.age = self.age + executed if autonomous else 0
        return dict(self._charge(executed, total_calls), age=self.age)

    def metrics(self):
        return dict(super().metrics(), min_overlap=MIN_OVERLAP, drift_weight=DRIFT_WEIGHT,
                    price_scale=PRICE_SCALE, age_mm=AGE_MM, controller=CONTROLLER)
