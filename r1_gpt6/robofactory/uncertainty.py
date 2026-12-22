"""Paired RoboFactory experiments: independent vs joint planning, same R1 gate."""
import numpy as np

from . import risk as risk_gate, semantic, temporal

GATED = ("adaptive_uncertain", "joint_uncertain", risk_gate.CONTROLLER, semantic.CONTROLLER, temporal.CONTROLLER)
FIXED_JOINT = "joint_fixed50"
JOINT = ("joint", FIXED_JOINT, "joint_uncertain", risk_gate.CONTROLLER, semantic.CONTROLLER, temporal.CONTROLLER)
HYBRIDS = ("plan_correct", "adaptive", "joint", FIXED_JOINT, *GATED)
SAMPLES = 3
POSITION_M = .03
ROTATION_RAD = .20
MIN_PREFIX = 10
MAX_SKIPS = 2

CONTEXT = """
R1 may execute a consensus prefix without REVIEW. Treat previous.review=null as
unreviewed execution. Use its actual execution and the latest images. Follow the
operation in the current request, even after skipped reviews.
"""


def draw_ids(index):
    # Independent streams for 0..2**24-1 decisions. Draw 0 reproduces the original R1 noise.
    if not 0 <= index < 2**24:
        raise ValueError("Invalid decision index")
    return [index + (draw << 24) for draw in range(SAMPLES)]


def gate(samples, arms, last_grip, remaining, *, force=None, risk=None, skips=0, semantic_gate=None):
    """Choose one whole multi-arm sample and stop before the first uncertain tick."""
    if samples.shape != (SAMPLES, 50, len(arms), 8) or not np.isfinite(samples).all():
        raise ValueError("Invalid R1 samples")
    horizon = min(50, remaining)
    if horizon < 1:
        raise ValueError("Exhausted simulation budget")
    samples = samples[:, :horizon]
    poses = np.array([[[arm.fk(row[:7]) for arm, row in zip(arms, tick)]
                       for tick in sample] for sample in samples])
    if not np.isfinite(poses).all():
        raise ValueError("Invalid R1 forward kinematics")
    # Pairwise translation and geodesic rotation distances, per tick and arm.
    p = poses[..., :3, 3]
    r = poses[..., :3, :3]
    distance = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
    if isinstance(semantic_gate, temporal.TemporalGate):
        return semantic_gate.gate_positions(distance, p, force)
    if semantic_gate is not None:
        return semantic_gate.gate(distance, force)
    trace = (r[:, None] * r[None, :]).sum(axis=(-2, -1))
    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    closed = samples[..., 7] < 0
    disagree = closed[:, None] != closed[None, :]
    cost = distance / POSITION_M + angle / ROTATION_RAD + disagree
    spread = distance.max(axis=(0, 1, 3))
    rotation = angle.max(axis=(0, 1, 3))
    grip = (closed != (np.asarray(last_grip) < 0)).any(axis=(0, 2))
    extra = {}
    if risk is None:
        unsafe = (spread > POSITION_M) | (rotation > ROTATION_RAD) | grip
    else:
        blocked, capped, detail = risk.limits(samples, last_grip, distance, angle, skips, POSITION_M, ROTATION_RAD)
        unsafe = blocked | grip
        extra["risk"] = detail
    prefix = int(np.flatnonzero(unsafe)[0]) if unsafe.any() else horizon
    reason = force
    if not reason and prefix < min(horizon, MIN_PREFIX):
        reason = "gripper" if grip[prefix] else "dispersion"
        if risk is not None and capped[prefix]:
            reason = "precision_limit"
    release = 0 if reason else prefix
    # A reviewed proposal is shown in full. For local execution, choose by prefix only.
    medoid = int(cost[:, :, :release or horizon].sum(axis=(1, 2, 3)).argmin())
    return dict(draw=medoid, skip_steps=release, reason=reason or "consensus",
                position_limit_m=POSITION_M, rotation_limit_rad=ROTATION_RAD,
                min_prefix=MIN_PREFIX, max_skips=MAX_SKIPS,
                spread_m=spread.tolist(), spread_rad=rotation.tolist(), grip_event=grip.tolist(), **extra)
