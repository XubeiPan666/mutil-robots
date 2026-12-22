"""Independent per-arm review under one shared RoboFactory control clock."""
import numpy as np

from ..reviewer import decision_schema
from ..upstream.action_edit_kinematics import edited_targets
from ..upstream.gate_assessment import GATE_INSTRUCTION, validate_assessment
from ..upstream.validation import validate_response
from .generate import validate


# Offline techniques from RoboFactory planner/solutions. Never query the scene for objects.
CAMERA = (
    "Panda-0 and panda-1 support the camera from opposite sides. The demonstrated lift "
    "keeps BOTH camera grippers OPEN while raising together. Do not veto that lift for "
    "lack of closure. Check support and actual object motion. Panda-2 pinches and lifts the meat."
)
STACK = (
    "Pick cubes in parallel when clear. Hold waiting cubes securely away from the stack. "
    "Center the carried cube over the supporting face, verify height before opening, then "
    "withdraw vertically before moving sideways. Protect the existing stack during recovery."
)
SKILLS = {
    "PickMeat": "Straddle a narrow section of meat with open pads. Close at contact, maintain closure while "
                "lifting and verify motion. After a miss, back off above it instead of pushing it along the table.",
    "StackCube": "Pinch blue from above, lift, center over pink, lower, release and clear the stack.",
    "StrikeCube": "Grasp the handle, keep the jaws closed, raise and orient the hammer head above the cube "
                  "and strike its top with the head.",
    "LiftBarrier": "Approach opposite ends, close both grippers and lift together with balanced heights.",
    "PassShoe": "Panda-0 approaches from above, pinches a shoe edge, lifts slightly and stages the shoe "
                "on the table between arms. Release and clear before panda-1 regrips and delivers to the mark.",
    "PlaceFood": "Panda-1 lifts the lid by its handle and keeps it clear. Panda-0 lifts the meat, moves "
                 "over the open pot, then releases inside.",
    "TwoRobotsStackCube": STACK + " Panda-0 places blue on the mark, panda-1 places green on blue.",
    "ThreeRobotsStackCube": STACK + " Build on the mark in blue, green, red order with arms 0, 1, 2.",
    "CameraAlignment": CAMERA + " Raise camera and meat together with the meat facing the lens.",
    "TakePhoto": CAMERA + " Present meat to the raised camera. Panda-3 uses closed fingers to press "
                 "the shutter after alignment.",
    "LongPipelineDelivery": "Relay the shoe along arms 3, 2, 1, 0. Each places it within reach of the "
                            "next arm and retreats before the next pickup. Arm 0 finishes on the mark.",
}

_INTRO = """Alternate PLAN and REVIEW. Do not use tools. On PLAN select one listed atomic
instruction per arm from the public goal, robot measurements, RGB and previous execution.
Use the task technique as guidance. head_camera_agentN corresponds to panda-N.
On REVIEW assess the full 50-point proposal per arm. Keep the PLAN assignments this turn.
"""
_DYNAMIC_LENGTH = """
Choose ONE shared steps count from 1 through prefix_cap. Each step is one control tick
for all arms. Choose long prefixes for clear free motion, short ones to verify grasps,
releases, obstacles or handoffs. Respect existing progress. Report visible reasons.
"""
_FIXED_LENGTH = """
For every REVIEW and non-null JOINT review set steps to exactly prefix_cap (50
shared control ticks, or the remaining episode budget if smaller). No early
reobservation. Evaluate the entire interval for every arm. For edit/eef check
the R1 suffix too. For generate cover the whole interval, including any waiting
or settling, with the final until_step equal to prefix_cap. Report visible reasons.
"""
_ARM_RULES = """Choose independently for each arm:
student: execute the R1 prefix unchanged. Prefer this when aligned.
edit: ramp a world offset up to 0.05 m and 0.35 rad over correct_steps, optionally
override gripper immediately. eef: track one absolute pose within the same limits
from the current TCP with a fixed gripper for correct_steps. For either, correct_steps
is 1..steps and any suffix rejoins R1. Check for discontinuities.
generate: replace this arm's entire prefix with your own ordered TCP sequence.
Use on observed failure or wrong intent, especially repeated misses or when a single
offset/pose cannot recover. Never repeat a failed strategy indefinitely. Return to
student when viable. Provide 1..steps points. Each tcp is [x,y,z,qw,qx,qy,qz,gripper]
in absolute world metres, unit wxyz, -1 closed to +1 open. Each point is tracked
through its inclusive until_step (strictly increasing from at least 1, last equals
steps). {example}
Allow settling and maintain grip while lifting. All Cartesian corrections use
bounded tracking (up to 2 cm, 0.1 rad and 0.05 rad/joint per tick). Reobserve after steps.
"""


ACTION_RULES = _DYNAMIC_LENGTH + _ARM_RULES.format(
    example="E.g. 8,12,24 tracks approach for 8 ticks, close for 4, lift for 12.")
FIXED_ACTION_RULES = _FIXED_LENGTH + _ARM_RULES.format(
    example="For example, for 50 ticks use 8,12,50 for approach, close, then lift.")
INSTRUCTIONS = _INTRO + GATE_INSTRUCTION + ACTION_RULES


def _object(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def schema(req):
    fields = decision_schema(req, arm_names=req["arm_order"])["properties"]
    cap = req["prefix_cap"]
    name = req["arm_order"][0]
    count = dict(type="integer", minimum=1, maximum=cap)
    point = _object(until_step=count, tcp=dict(type="array", minItems=8, maxItems=8, items=dict(type="number")))

    def option(mode, **props):
        if req.get("risk_adaptive") or req.get("semantic_gate") or req.get("temporal_gate"):
            props["precision"] = dict(type="string", enum=["low", "high"])
        if req.get("semantic_gate"):
            props["expected_horizon"] = dict(type="integer", minimum=0, maximum=req["remaining_sim_steps"])
        return _object(mode=dict(type="string", enum=[mode]), **props)

    action = dict(anyOf=[
        option("student"),
        option("edit", correct_steps=count, edit=fields["edit"]["properties"][name]),
        option("eef", correct_steps=count, target=fields["target"]["properties"][name]),
        option("generate", points=dict(type="array", minItems=1, maxItems=cap, items=point)),
    ])
    length = dict(count, minimum=cap) if req.get("release_policy") == "fixed50" else count
    return _object(request_id=fields["request_id"], reason=fields["reason"], steps=length,
                   assessment=fields["assessment"], arms=_object(**dict.fromkeys(req["arm_order"], action)))


def generated(points, steps):
    """Expand timed targets without interpolating gripper events or advancing other arms."""
    rows = validate([p["tcp"] for p in points], 1, steps)[:, 0]
    goals, grip = [], []
    for p, row in zip(points, rows):
        end = p["until_step"]
        if type(end) is not int or not len(goals) < end <= steps:
            raise ValueError("until_step must increase in 1..steps")
        duration = end - len(goals)
        goals.extend([dict(position=row[:3], quaternion_wxyz=row[3:7])] * duration)
        grip.extend([row[7]] * duration)
    if len(goals) != steps:
        raise ValueError("Last until_step must equal steps")
    return goals, grip


def select(req, reply, chunk, arms):
    names, steps = req["arm_order"], reply["steps"]
    cap = min(50, len(chunk), req["prefix_cap"], req["remaining_sim_steps"])
    if req.get("release_policy") == "fixed50":
        required = min(50, req["remaining_sim_steps"])
        if type(steps) is not int or steps != required or cap != required:
            raise ValueError(f"Fixed review requires exactly {required} steps")
    if type(steps) is not int or not 1 <= steps <= cap:
        raise ValueError(f"Choose 1..{cap} steps")
    if reply["request_id"] != req["request_id"] or set(reply["arms"]) != set(names):
        raise ValueError("Review ID or arm layout mismatch")
    if not reply["reason"].strip():
        raise ValueError("Review needs a reason")
    changed = any(a["mode"] != "student" for a in reply["arms"].values())
    # Apply the original observed-failure/wrong-intent gate to all takeovers.
    validate_assessment(dict(reply, mode="edit" if changed else "student"), req)
    selected = chunk[:steps].copy()
    corrections = {}
    for i, name in enumerate(names):
        action = reply["arms"][name]
        mode = action["mode"]
        if mode == "student":
            continue
        if mode == "generate":
            goals, selected[:, i, 7] = generated(action["points"], steps)
        else:
            n = action["correct_steps"]
            if type(n) is not int or not 1 <= n <= steps:
                raise ValueError("correct_steps must be in 1..steps")
            if mode == "edit":
                edit = action["edit"]
                goals = edited_targets(req["student_eef_trajectory"][name], n, edit, cap=steps)
                if edit["gripper"] != "keep":
                    selected[:n, i, 7] = -1 if edit["gripper"] == "closed" else 1
            elif mode == "eef":
                target = action["target"].copy()
                q = np.asarray(target["quaternion_wxyz"], dtype=float)
                if q.shape != (4,) or not abs(np.linalg.norm(q) - 1) <= .03:
                    raise ValueError("Use a unit wxyz quaternion")
                target["quaternion_wxyz"] = (q / np.linalg.norm(q)).tolist()
                validate_response(dict(mode=mode, steps=n, reason=reply["reason"], target=target,
                                       request_id=reply["request_id"]),
                                  dict(request_id=req["request_id"], current_eef=req["current_eef"][name]), cap=steps)
                goals = [target] * n
                selected[:n, i, 7] = -1 if target["gripper_closed"] else 1
            else:
                raise ValueError(f"Unknown arm mode {mode}")
        corrections[i] = (arms[i], goals)
    return selected, corrections
