"""Atomic GPT planning and per-arm R1 review, independent of simulator task state."""
import json
import time
import uuid

import numpy as np

from ..controller import apply_decision, write_json
from ..kinematics import RobotArm, pose
from ..reviewer import decision_schema, png, review_prompt
from ..upstream.gate_assessment import GATE_INSTRUCTION
from . import adaptive, uncertainty
from .risk import Risk
from .semantic import SemanticGate
from .temporal import TemporalGate
from .phases import PLAN
from .tasks import TASKS

INSTRUCTIONS = """Alternate PLAN and REVIEW at each observation. Do not use tools.
PLAN: choose one listed atomic instruction per arm for R1. Coordinate from the public
goal, measured robot state, previous execution and RGB. Repeat or retry as needed.
Respond with the plan schema only. head_camera_agentN is the view for panda-N.
REVIEW: check the joint action of all arms, using the 50 candidate TCP points for
each. Positions are absolute world metres, quaternions wxyz, joint angles radians.
Negative gripper commands close and positive open. Keep the PLAN instructions for
this decision. A new PLAN follows execution. Apply the following rules only on REVIEW:
""" + GATE_INSTRUCTION + """
Use student with all arms follow, or edit/eef with at least one hold or correct.
hold freezes measured joints and keeps the last gripper command. For correct use
world-frame offsets (edit) or a nearby absolute TCP (eef). The Euclidean limit
is 0.05 m and the rotation limit is 0.35 rad. Unused fields take zero offsets,
keep and identity quaternion. Always return nonempty reasons and evidence.
"""


JOINT_INSTRUCTIONS = """Do not use tools. PLAN once at the initial observation. Select one listed
instruction per arm using only the public goal, robot measurements and RGB. Use skill_guidance.
head_camera_agentN corresponds to panda-N. REVIEW evaluates a fresh proposal after PLAN or a skill
switch. JOINT evaluates a proposal made with the last executed skills at a NEW observation.
On JOINT select the best current atomic instruction for EACH arm from choices, exactly as
in PLAN. Use the observed outcome and goal to decide. The candidate was predicted using the
previous skills, which may be obsolete. Explicitly name the desired skill for every arm.
If ANY chosen instruction differs from instructions, set review=null. The stale proposal
will be discarded. R1 predicts again with your choices at the SAME observation, then you
will REVIEW the new proposal before execution. Do not change skills just to fix poor motion.
If ALL chosen instructions match instructions, provide a complete review now. On REVIEW
and when filling the JOINT review, assess all 50 points per arm. Keep the current
assignments for this execution. The following action rules apply only when reviewing actions.
""" + GATE_INSTRUCTION + adaptive.ACTION_RULES


def joint_schema(req):
    # Make the actual per-arm choices authoritative. Never infer a switch from free text.
    result = plan_schema(req["choices"], req["request_id"])
    review = adaptive.schema(req)
    del review["properties"]["request_id"]
    review["required"].remove("request_id")
    result["properties"]["review"] = dict(anyOf=[dict(type="null"), review])
    result["required"].append("review")
    return result


def choices(task):
    # No transitions, durations, demonstration phase IDs or future instructions.
    return {f"panda-{i}": sorted({phase["prompts"][i] for phase in PLAN[task]})
            for i in range(TASKS[task][0])}


def plan_schema(options, request_id):
    fields = {name: dict(type="string", enum=commands) for name, commands in options.items()}
    fields.update(request_id=dict(type="string", enum=[request_id]), reason=dict(type="string"))
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


class Hybrid:
    def __init__(self, task, reviewer, names, solver, agents, dt, limit, *, dynamic=False, joint=False,
                 risk=False, semantic=False, temporal=False, task_spec=None):
        self.joint = joint
        self.semantic = SemanticGate(names) if semantic else None
        if temporal:
            self.semantic = TemporalGate(names)
        self.risk = Risk(names) if risk else None
        self.switches = 0
        self.skips = self.consecutive_skips = self.local_steps = 0
        dynamic = dynamic or joint
        self.dynamic = dynamic
        if task_spec is None:
            self.technique = adaptive.SKILLS[task] if dynamic else None
            self.options = choices(task)
            self.goal = TASKS[task][1]
        else:
            self.goal, self.technique, self.options = task_spec
        self.reviewer = reviewer
        self.names = names
        self.solver = solver
        self.agents = agents
        if list(self.options) != names or len(agents) != len(names) or len(solver.planner) != len(names):
            raise ValueError("RoboFactory arm layout mismatch")
        self.dt = dt
        self.limit = limit
        self.previous = None
        self.last_images = {}
        self.last_grip = None
        self.wait = 0.
        self.calls = self.retries = self.changed = 0

    def ask(self, prompt, images, schema):
        start = time.monotonic()
        reply = self.reviewer.review_content(prompt, images, schema)
        self.wait += time.monotonic() - start
        self.calls += 1
        write_json(self.folder / "usage.json", dict(total=self.reviewer.rpc.total, limits=self.reviewer.rpc.limits))
        return reply

    def camera_images(self, obs):
        return {name: png(sensor["rgb"][0].cpu().numpy()) for name, sensor in obs["sensor_data"].items()}

    def observe(self, folder, obs, steps, index):
        self.folder = folder
        self.arms = [RobotArm(p, a) for p, a in zip(self.solver.planner, self.agents)]
        if self.last_grip is None:
            self.last_grip = [1. if arm.q[7:].sum() > .04 else -1. for arm in self.arms]
        images = self.camera_images(obs)
        for name, data in images.items():
            (folder / (name + ".png")).write_bytes(data)
        self.images = {"previous_" + k: v for k, v in self.last_images.items()}
        self.images.update({"current_" + k: v for k, v in images.items()})
        self.last_images = images
        self.state = dict(
            task=self.goal, arm_order=self.names, step_id=index, sim_step=steps, max_sim_steps=self.limit,
            remaining_sim_steps=self.limit - steps, control_dt=self.dt, previous=self.previous,
            current_state={k: a.q.tolist() for k, a in zip(self.names, self.arms)},
            current_eef={k: pose(a.measured) for k, a in zip(self.names, self.arms)},
            previous_gripper_command=dict(zip(self.names, self.last_grip)),
        )
        if self.dynamic:
            self.state["skill_guidance"] = self.technique

    def plan(self, folder, obs, steps, index):
        self.observe(folder, obs, steps, index)
        if self.joint and index > 0:
            write_json(folder / "plan.json", dict(self.prompts, source="carry"))
            return [self.prompts[k] for k in self.names]
        rid = uuid.uuid4().hex
        req = dict(self.state, request_id=rid, operation="PLAN", choices=self.options)
        write_json(folder / "plan_request.json", req)
        plan = self.ask(json.dumps(req, allow_nan=False), self.images, plan_schema(self.options, rid))
        write_json(folder / "plan.json", plan)
        if plan.get("request_id") != rid or any(plan.get(k) not in self.options[k] for k in self.names):
            raise ValueError("Invalid GPT plan")
        self.prompts = {k: plan[k] for k in self.names}
        return list(self.prompts.values())

    def screen(self, samples, *, after_switch=False):
        force = None
        if not self.previous:
            force = "first"
        elif after_switch or self.prompts != self.previous["instructions"]:
            force = "new_skill"
        elif self.risk and self.risk.alert:
            force = "grip_alert"
        elif not self.semantic and self.consecutive_skips >= uncertainty.MAX_SKIPS:
            force = "periodic"
        result = uncertainty.gate(samples, self.arms, self.last_grip, self.state["remaining_sim_steps"],
                                  force=force, risk=self.risk, skips=self.consecutive_skips, semantic_gate=self.semantic)
        prefix = "switched_" if after_switch else ""
        np.save(self.folder / (prefix + "samples.npy"), samples)
        write_json(self.folder / (prefix + "gate.json"), result)
        chunk = samples[result["draw"]]
        if not result["skip_steps"]:
            self.consecutive_skips = 0
            return chunk, self.review(chunk, after_switch=after_switch)
        if self.risk:
            self.risk.carry(result)
        self.skips += 1
        self.consecutive_skips += 1
        self.corrections = {}
        self.previous = dict(instructions=self.prompts, current_state=self.state["current_state"],
                             current_eef=self.state["current_eef"], review=None,
                             consensus_steps=result["skip_steps"])
        return chunk, chunk[:result["skip_steps"]]

    def review(self, chunk, *, after_switch=False):
        """None discards the proposal and requires fresh inference at the same observation."""
        joint = self.joint and self.state["step_id"] > 0 and not after_switch
        cap = min(50, self.state["remaining_sim_steps"])
        req = dict(self.state, request_id=uuid.uuid4().hex, stage="plan_correct", instructions=self.prompts,
                   release_policy="matched50", prefix_cap=cap, remaining_waypoints=self.state["remaining_sim_steps"],
                   student_eef_trajectory={k: a.preview(chunk[:, i, :]) for i, (k, a) in
                                           enumerate(zip(self.names, self.arms))})
        if self.dynamic:
            req.update(operation="REVIEW", release_policy="adaptive")
            if self.risk:
                req.update(risk_adaptive=True, gripper_alert=self.risk.alert)
            if isinstance(self.semantic, TemporalGate):
                req["temporal_gate"] = True
            elif self.semantic:
                req["semantic_gate"] = True
            if joint:
                req.update(operation="JOINT", choices=self.options)
            prompt = json.dumps(req, allow_nan=False)
            schema = joint_schema(req) if joint else adaptive.schema(req)
        else:
            prompt = review_prompt(req)
            schema = decision_schema(req, arm_names=self.names)
        write_json(self.folder / "request.json", req)
        images = self.images
        for attempt in range(3):
            raw = self.ask(prompt, images, schema)
            try:
                reply = raw
                if joint:
                    if raw["request_id"] != req["request_id"]:
                        raise ValueError("Stale joint decision")
                    new = {k: raw[k] for k in self.names}
                    if any(new[k] not in self.options[k] for k in self.names):
                        raise ValueError("Choose only listed instructions")
                    if not isinstance(raw["reason"], str) or not raw["reason"].strip():
                        raise ValueError("Explain the skill selection")
                    if new != self.prompts:
                        # Even if a review was included, it cannot authorize stale actions.
                        write_json(self.folder / "switch.json", raw)
                        (self.folder / "request.json").rename(self.folder / "discarded_request.json")
                        self.prompts = new
                        self.switches += 1
                        return None
                    if not isinstance(raw["review"], dict):
                        raise ValueError("Unchanged skills require a complete review")
                    write_json(self.folder / "joint.json", raw)
                    reply = dict(raw["review"], request_id=raw["request_id"])
                if self.dynamic:
                    selected, corrections = adaptive.select(req, reply, chunk, self.arms)
                    if self.risk:
                        self.risk.reviewed(reply)
                    if self.semantic:
                        self.semantic.reviewed(reply, req["remaining_sim_steps"])
                else:
                    selected, _, corrections = apply_decision(
                        req, reply, chunk.reshape(50, -1), self.arms, arm_names=self.names)
                break
            except (ValueError, KeyError, TypeError) as exc:
                prefix = "invalid_joint" if joint else "invalid"
                write_json(self.folder / f"{prefix}_{attempt}.json", dict(error=str(exc), response=raw))
                if attempt == 2:
                    raise
                self.retries += 1
                operation = "JOINT" if joint else "REVIEW"
                prompt = f"{operation} validation failed: {exc}. Nothing executed. Correct the same review."
                images = {}
        write_json(self.folder / "review.json", reply)
        self.previous = dict(instructions=self.prompts, current_state=req["current_state"],
                             current_eef=req["current_eef"], review=reply)
        self.corrections = corrections
        self.changed += int(bool(corrections) if self.dynamic else reply["mode"] != "student")
        return selected.reshape(reply["steps"], len(self.names), 8)

    def resolve(self, target, index, state):
        for i, (arm, goals) in self.corrections.items():
            if index < len(goals):
                target[i, :7] = arm.bounded_step(goals[index], state[i, :7])

    def record(self, actions, record):
        if self.dynamic and self.previous["review"] is None:
            self.local_steps += len(actions)
            record.update(requested_steps=self.previous["consensus_steps"], executed_steps=len(actions),
                          modes={k: "r1_consensus" for k in self.names})
        elif self.dynamic:
            review = self.previous["review"]
            record.update(requested_steps=review["steps"], executed_steps=len(actions),
                          modes={k: v["mode"] for k, v in review["arms"].items()})
        if self.semantic:
            record["semantic"] = self.semantic.record(len(actions), self.calls, self.previous["review"] is None)
        self.last_grip = record["issued_grippers"][-1]
        self.previous["execution"] = record
        np.save(self.folder / "selected.npy", np.stack(actions))

    def metrics(self, decisions):
        reviews = decisions - self.skips
        if self.joint:
            return dict(calls=self.calls, gpt_plans=1, gpt_reviews=reviews + self.switches,
                        joint_requests=reviews - 1, skill_switches=self.switches,
                        executed_reviews=reviews, retries=self.retries, changed_decisions=self.changed,
                        wait_s=self.wait, tokens=self.reviewer.rpc.total)
        return dict(calls=self.calls, gpt_plans=decisions, gpt_reviews=reviews, retries=self.retries,
                    changed_decisions=self.changed, wait_s=self.wait, tokens=self.reviewer.rpc.total)
