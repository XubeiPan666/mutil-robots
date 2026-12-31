"""Structured robot action requests. The runner owns the only tool, a local R1 policy."""
from ..upstream.gate_assessment import GATE_INSTRUCTION
from . import adaptive, generate

_COMMON = """Control all arms jointly from the task, measurements, execution history
and RGB. Previous images precede the last execution. head_camera_agentN belongs to panda-N.
Plan within the specified roles, ordering, simultaneous actions and continuous holds.
Never use shell or external tools. Respond only to the current operation.

[COOPERATION AND CLEARANCE]
During ACT and TOOL_REVIEW, treat each gripper and its held object as one moving body.
Check clearance along the whole trajectory, including intermediate poses and simultaneous
motion of other arms. Account for the object's size and orientation, nearby objects,
container rims, handles and other grippers. Keep grasps secure during transport.
If clearance is uncertain, stop short of the obstacle and reobserve before proceeding.
If blocked, consider moving the supporting arm or reorienting its load to open a path.
Check that the path actually opened before entering. Only stage, regrasp, change roles
or reorder actions when the task allows it. Preserve required support throughout.

[CONTACT AND RECOVERY]
For pinch grasps, choose opposed stable surfaces and match wrist angle and depth
to the shape. Check that the object follows a small lift before long transfers.
Compare measured motion and RGB across turns. A commanded pose is not proof of arrival.
If progress stalls, recheck all success conditions. Change the approach, contact or
support instead of repeating a miss that pushes the object farther out of reach.
When depth is unclear, try a small controlled change on one axis, then judge its
effect in the next observation. Preserve completed work and avoid blind oscillation.
"""

_SELECT = """Consider a listed R1 skill for precise contact or a direct recovery if needed.

ACT: report previous_outcome from the last execution (not_started only on the first turn)
and a concise visible reason. Choose exactly one decision based on expected task progress:
* direct: generate synchronized points for ALL arms now. For each of 1..max_points rows
concatenate [x,y,z,qw,qx,qy,qz,gripper] in arm_order, world TCP metres, unit wxyz,
-1 closed to +1 open. Hold idle poses and keep gripper commands. Each point is tracked
by a bounded update and interpolation and can consume multiple control ticks.
* call_r1: request expert proposals for one or more arms. Fill skills with one exact
listed atomic instruction per requested arm and null elsewhere. R1 is a demonstration
policy, useful for difficult contacts, coordination or recovery. It costs an extra review.
Prefer direct when sufficient. Reconsider strategies after misses. No motion happens yet.
"""

_ALL = """
ACT: report previous_outcome from the last execution (not_started only on the first turn)
and a concise visible reason. Always choose call_r1. Assign exactly one listed atomic
instruction to EVERY arm, including waiting or supporting arms. Never use null.
No motion happens yet. Reconsider strategies after misses.
"""

_REVIEW = """
TOOL_REVIEW: same observation. Review all 50 points for every requested arm together.
No further tool call. For each such arm follow, correct or replace its candidate under
the rules below. For arms without a candidate ALWAYS use generate, including timed
holds for idle arms. Those arms do not need failure evidence. Assess intent and
takeover evidence only for requested proposals. All arms share one control clock.
The following rules apply only to TOOL_REVIEW:
""" + GATE_INSTRUCTION + adaptive.ACTION_RULES


INSTRUCTIONS = _COMMON + _SELECT + _REVIEW
ALL_ARM_INSTRUCTIONS = _COMMON + _ALL + _REVIEW

_BLIND = """
BLIND_EXECUTE: same observation. Keep the assigned skills. R1 controls all arms
listed in instructions. Their motion is hidden and will execute unchanged.
Choose one shared steps count from 1 through prefix_cap and give a visible reason.
Use longer intervals for clear motion and shorter intervals for contact or handoffs.
Only supply points for the arms in generate_for, including timed holds for idle arms.
When generate_for is empty, return only request_id, reason and steps.
For each such arm give 1..steps timed TCP targets. Each tcp is
[x,y,z,qw,qx,qy,qz,gripper] in absolute world metres, unit wxyz, -1 closed to +1 open.
Track each point through its inclusive until_step, strictly increasing from at
least 1 and ending at steps. Each step is one synchronized control tick. Tracking
is bounded to 2 cm, 0.1 rad and 0.05 rad/joint per tick. No further tool call.
"""


CONTEXT_INSTRUCTIONS = INSTRUCTIONS + _BLIND.replace(
    "Their motion is hidden and will execute unchanged.",
    "Their proposals are hidden. Lock timing and unassigned actions before isolated reviews.",
)
ARM_INSTRUCTIONS = _COMMON.replace("ACT and TOOL_REVIEW", "ARM_REVIEW") + """
ARM_REVIEW: assess only target_arm. All roles and skill assignments are fixed.
Use the supplied observation, executed history and visible 50-tick TCP proposals.
Do not infer that an arm with an unseen proposal is stationary. Do not return
commands for other arms. Echo the fixed steps exactly. One step is one joint
control tick. Positions are world metres, quaternions wxyz, negative grip closes.
Follow the assessment rules for target_arm only. Provide a concise reason.
""" + GATE_INSTRUCTION + adaptive.ARM_RULES


def instructions(sd, jar):
    if jar == "on":
        return ALL_ARM_INSTRUCTIONS if sd == "off" else INSTRUCTIONS
    if sd == "off":
        return _COMMON.replace("ACT and TOOL_REVIEW", "ACT") + _ALL + (
            "Choose steps in 1..max_points now. The assigned arms execute that many "
            "synchronized control ticks of the raw R1 motion without further input.")
    return (_COMMON.replace("TOOL_REVIEW", "BLIND_EXECUTE")
            + _SELECT.replace("an extra review", "an extra decision") + _BLIND)


def task_text(success, roles, technique, recovery):
    """Use the same static task sections for ACT and TOOL_REVIEW on both benchmarks."""
    return (
        f"[SUCCESS CONDITIONS]\n{success}\n[ACTIONS AND ARM ROLES]\n{roles}",
        f"[OPERATION GUIDANCE]\n{technique}\n[FAILURE RECOVERY]\n{recovery}",
    )


def _object(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def act_schema(req):
    options = req["choices"]
    points = generate.schema(len(options), req["max_points"])["properties"]["points"]
    skills = {k: dict(anyOf=[dict(type="string", enum=v), dict(type="null")]) for k, v in options.items()}
    direct = _object(action_type=dict(type="string", enum=["direct"]), points=points)
    if req.get("require_all_arms"):
        skills = {k: dict(type="string", enum=v) for k, v in options.items()}
    call = _object(action_type=dict(type="string", enum=["call_r1"]), skills=_object(**skills))
    if req.get("choose_steps_now"):
        call["properties"]["steps"] = dict(type="integer", minimum=1, maximum=req["max_points"])
        call["required"].append("steps")
    outcomes = ["not_started"] if req["step_id"] == 0 else ["progressing", "failed", "uncertain", "recovered"]
    return _object(request_id=dict(type="string", enum=[req["request_id"]]),
                   previous_outcome=dict(type="string", enum=outcomes),
                   reason=dict(type="string"), decision=call if req.get("require_all_arms") else dict(anyOf=[direct, call]))


def parse_act(req, reply):
    if reply["request_id"] != req["request_id"] or not reply["reason"].strip():
        raise ValueError("ACT needs the current request ID and reason")
    if reply["previous_outcome"] not in act_schema(req)["properties"]["previous_outcome"]["enum"]:
        raise ValueError("Invalid previous outcome")
    choice = reply["decision"]
    options = req["choices"]
    if req.get("require_all_arms") and choice["action_type"] != "call_r1":
        raise ValueError("All arms require an R1 skill before joint review")
    if choice["action_type"] == "direct" and set(choice) == {"action_type", "points"}:
        return {}, generate.validate(choice["points"], len(options), req["max_points"])
    expected = {"action_type", "skills"}
    if req.get("choose_steps_now"):
        expected.add("steps")
        if type(choice.get("steps")) is not int or not 1 <= choice["steps"] <= req["max_points"]:
            raise ValueError("Choose steps in 1..max_points")
    if choice["action_type"] != "call_r1" or set(choice) != expected:
        raise ValueError("Select direct or call_r1")
    skills = choice["skills"]
    if not isinstance(skills, dict) or set(skills) != set(options):
        raise ValueError("Specify a skill or null for every arm")
    selected = {k: skills[k] for k in options if skills[k] is not None}
    if req.get("require_all_arms") and len(selected) != len(options):
        raise ValueError("Assign a listed R1 skill to every arm, including idle arms")
    if not selected or any(v not in options[k] for k, v in selected.items()):
        raise ValueError("Request at least one arm, using only its listed skills")
    return selected, None


def review_schema(req):
    result = adaptive.schema(req)
    fields = result["properties"]["arms"]["properties"]
    for name in fields:
        if name not in req["instructions"]:
            fields[name] = next(obj for obj in fields[name]["anyOf"]
                                if obj["properties"]["mode"]["enum"] == ["generate"])
    return result


def blind_schema(req):
    cap = req["prefix_cap"]
    count = dict(type="integer", minimum=1, maximum=cap)
    fields = dict(request_id=dict(type="string", enum=[req["request_id"]]),
                  reason=dict(type="string"), steps=count)
    if req["generate_for"]:
        point = _object(until_step=count, tcp=dict(type="array", minItems=8, maxItems=8,
                                                   items=dict(type="number")))
        points = dict(type="array", minItems=1, maxItems=cap, items=point)
        fields["arms"] = _object(**{k: _object(points=points) for k in req["generate_for"]})
    return _object(**fields)


def blind_select(req, reply, chunk, arms):
    # The only writable slots are the complement of the ACT assignments.
    names = req["arm_order"]
    free = [k for k in names if k not in req["instructions"]]
    keys = {"request_id", "reason", "steps"} | ({"arms"} if free else set())
    if (set(reply) != keys or reply["request_id"] != req["request_id"]
            or not reply["reason"].strip() or set(reply.get("arms", {})) != set(free)):
        raise ValueError("Supply only the requested unassigned arms and current request ID")
    steps = reply["steps"]
    if type(steps) is not int or not 1 <= steps <= min(req["prefix_cap"], len(chunk)):
        raise ValueError("Choose steps in 1..prefix_cap")
    selected = chunk[:steps].copy()
    corrections = {}
    for name in free:
        i = names.index(name)
        action = reply["arms"][name]
        if set(action) != {"points"}:
            raise ValueError("Provide timed points only")
        goals, selected[:, i, 7] = adaptive.generated(action["points"], steps)
        corrections[i] = (arms[i], goals)
    return selected, corrections
