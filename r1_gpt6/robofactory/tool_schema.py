"""Structured robot action requests. The runner owns the only tool, a local R1 policy."""
from ..upstream.gate_assessment import GATE_INSTRUCTION
from . import adaptive, generate

STRATEGY = "skill_first"

CONTROL = """Control all arms jointly from the task, measurements, execution history
and RGB. Previous images precede the last execution. head_camera_agentN belongs to panda-N.
Never use shell or external tools. Respond only to the current operation."""

ACT = """ACT: Plan roles yourself. Start with visual_evidence from CURRENT views. Locate objects relative to grippers
and destinations, noting occlusions and uncertainty. A new ACT means the episode is
still unsolved. Check previous_outcome against actual measurements and images, never
assume the last intended motion succeeded. Give a concise reason for the joint plan.
For each arm state its current subgoal and justify one route:
* r1: prefer the exact listed skill that semantically matches the subgoal, including
approach, waiting or retreat when applicable. R1 can continue a skill over several
rounds. Reuse it while progress is visible. Use only this arm's choices.
* uncovered: no listed skill covers the subgoal. Set skill to null and explain the gap.
* recovery: a listed skill applies but a visible failure or a specific exceptional
situation warrants manual recovery. Name that skill and give the evidence. Return to
r1 when viable. Never bypass a skill just to save a review.
If ANY arm routes to r1, choose call_r1. One batch is requested, nothing moves yet.
Otherwise choose direct and generate synchronized points for ALL arms now.
For each of 1..max_points rows concatenate [x,y,z,qw,qx,qy,qz,gripper] in arm_order,
world TCP metres, unit wxyz, -1 closed to +1 open. Hold idle poses and keep gripper
commands. Each point uses bounded tracking and can consume multiple control ticks."""

REVIEW = """TOOL_REVIEW: Review all 50 points for every requested arm together.
Judge progress toward the subgoal, not whether a single chunk finishes the skill.
For example an open gripper approaching the grasp site is not a miss just because
closure is not yet in the preview. Prefer student for aligned progress. For a real
failure or wrong intent choose the smallest effective correction or replace the path.
No further tool call. For each such arm follow, correct or replace its candidate under
the rules below. For arms without a candidate ALWAYS use generate, including timed
holds for idle arms. Those arms do not need failure evidence. Assess intent and
takeover evidence only for requested proposals. All arms share one control clock.
The following rules apply only to TOOL_REVIEW:
""" + GATE_INSTRUCTION + adaptive.ACTION_RULES

INSTRUCTIONS = "\n\n".join((CONTROL, ACT, REVIEW))


def _object(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def act_schema(req):
    options = req["choices"]
    points = generate.schema(len(options), req["max_points"])["properties"]["points"]
    text = dict(type="string")
    routing = {name: _object(subgoal=text, route=dict(type="string", enum=["r1", "uncovered", "recovery"]),
                             skill=dict(anyOf=[dict(type="string", enum=skills), dict(type="null")]),
                             reason=text) for name, skills in options.items()}
    direct = _object(action_type=dict(type="string", enum=["direct"]), points=points)
    call = _object(action_type=dict(type="string", enum=["call_r1"]))
    outcomes = ["not_started"] if req["step_id"] == 0 else ["progressing", "failed", "uncertain", "recovered"]
    return _object(request_id=dict(type="string", enum=[req["request_id"]]),
                   visual_evidence=text, previous_outcome=dict(type="string", enum=outcomes),
                   routing=_object(**routing), reason=text, decision=dict(anyOf=[direct, call]))


def parse_act(req, reply):
    if reply["request_id"] != req["request_id"] or not reply["reason"].strip() or not reply["visual_evidence"].strip():
        raise ValueError("ACT needs the current request ID, visual evidence and reason")
    if reply["previous_outcome"] not in act_schema(req)["properties"]["previous_outcome"]["enum"]:
        raise ValueError("Invalid previous outcome")
    choice = reply["decision"]
    options = req["choices"]
    routing = reply["routing"]
    if not isinstance(routing, dict) or set(routing) != set(options):
        raise ValueError("Specify routing for every arm")
    selected = {}
    for name, skills in options.items():
        arm = routing[name]
        route, skill = arm["route"], arm["skill"]
        if not arm["subgoal"].strip() or not arm["reason"].strip():
            raise ValueError(f"{name} needs a subgoal and route justification")
        if route == "uncovered" and skill is None:
            continue
        if route not in ("r1", "recovery") or skill not in skills:
            raise ValueError(f"{name}: r1/recovery require a listed skill, uncovered requires null")
        if route == "r1":
            selected[name] = skill
    if selected:
        if choice != {"action_type": "call_r1"}:
            raise ValueError("An arm requested R1. Choose call_r1 without points")
        return selected, None
    if choice["action_type"] != "direct" or set(choice) != {"action_type", "points"}:
        raise ValueError("No arm requested R1. Choose direct with synchronized points")
    return {}, generate.validate(choice["points"], len(options), req["max_points"])


def review_schema(req):
    result = adaptive.schema(req)
    fields = result["properties"]["arms"]["properties"]
    for name in fields:
        if name not in req["instructions"]:
            fields[name] = next(obj for obj in fields[name]["anyOf"]
                                if obj["properties"]["mode"]["enum"] == ["generate"])
    return result
