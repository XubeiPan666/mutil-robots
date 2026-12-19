"""Atomic GPT planning and per-arm R1 review, independent of simulator task state."""
import json
import time
import uuid

import numpy as np

from ..controller import apply_decision, write_json
from ..kinematics import RobotArm, pose
from ..reviewer import decision_schema, png, review_prompt
from ..upstream.gate_assessment import GATE_INSTRUCTION
from . import adaptive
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
world-frame offsets (edit) or an absolute TCP target (eef). The review protocol
does not impose a fixed correction magnitude. Unused fields take zero offsets,
keep and identity quaternion. Always return nonempty reasons and evidence.
"""


def choices(task):
    # No transitions, durations, demonstration phase IDs or future instructions.
    return {f"panda-{i}": sorted({phase["prompts"][i] for phase in PLAN[task]})
            for i in range(TASKS[task][0])}


def plan_schema(options, request_id):
    fields = {name: dict(type="string", enum=commands) for name, commands in options.items()}
    fields.update(request_id=dict(type="string", enum=[request_id]), reason=dict(type="string"))
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


class Hybrid:
    def __init__(self, task, reviewer, names, solver, agents, dt, limit, *, dynamic=False):
        self.dynamic = dynamic
        self.technique = adaptive.SKILLS[task] if dynamic else None
        self.reviewer = reviewer
        self.names = names
        self.solver = solver
        self.agents = agents
        self.options = choices(task)
        if list(self.options) != names or len(agents) != len(names) or len(solver.planner) != len(names):
            raise ValueError("RoboFactory arm layout mismatch")
        self.goal = TASKS[task][1]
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

    def plan(self, folder, obs, steps, index):
        self.folder = folder
        self.arms = [RobotArm(p, a) for p, a in zip(self.solver.planner, self.agents)]
        if self.last_grip is None:
            self.last_grip = [1. if arm.q[7:].sum() > .04 else -1. for arm in self.arms]
        images = {name: png(sensor["rgb"][0].cpu().numpy()) for name, sensor in obs["sensor_data"].items()}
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
        rid = uuid.uuid4().hex
        req = dict(self.state, request_id=rid, operation="PLAN", choices=self.options)
        write_json(folder / "plan_request.json", req)
        plan = self.ask(json.dumps(req, allow_nan=False), self.images, plan_schema(self.options, rid))
        write_json(folder / "plan.json", plan)
        if plan.get("request_id") != rid or any(plan.get(k) not in self.options[k] for k in self.names):
            raise ValueError("Invalid GPT plan")
        self.prompts = {k: plan[k] for k in self.names}
        return list(self.prompts.values())

    def review(self, chunk):
        cap = min(50, self.state["remaining_sim_steps"])
        req = dict(self.state, request_id=uuid.uuid4().hex, stage="plan_correct", instructions=self.prompts,
                   release_policy="matched50", prefix_cap=cap, remaining_waypoints=self.state["remaining_sim_steps"],
                   student_eef_trajectory={k: a.preview(chunk[:, i, :]) for i, (k, a) in
                                           enumerate(zip(self.names, self.arms))})
        if self.dynamic:
            req.update(operation="REVIEW", release_policy="adaptive")
            prompt = json.dumps(req, allow_nan=False)
            schema = adaptive.schema(req)
        else:
            prompt = review_prompt(req)
            schema = decision_schema(req, arm_names=self.names)
        write_json(self.folder / "request.json", req)
        images = self.images
        for attempt in range(3):
            reply = self.ask(prompt, images, schema)
            try:
                if self.dynamic:
                    selected, corrections = adaptive.select(req, reply, chunk, self.arms)
                else:
                    selected, _, corrections = apply_decision(
                        req, reply, chunk.reshape(50, -1), self.arms, arm_names=self.names)
                break
            except (ValueError, KeyError, TypeError) as exc:
                write_json(self.folder / f"invalid_{attempt}.json", dict(error=str(exc), response=reply))
                if attempt == 2:
                    raise
                self.retries += 1
                prompt = f"REVIEW validation failed: {exc}. Nothing executed. Correct the same review."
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
        if self.dynamic:
            review = self.previous["review"]
            record.update(requested_steps=review["steps"], executed_steps=len(actions),
                          modes={k: v["mode"] for k, v in review["arms"].items()})
        self.last_grip = record["issued_grippers"][-1]
        self.previous["execution"] = record
        np.save(self.folder / "selected.npy", np.stack(actions))

    def metrics(self, decisions):
        return dict(calls=self.calls, gpt_plans=decisions, gpt_reviews=decisions, retries=self.retries,
                    changed_decisions=self.changed, wait_s=self.wait, tokens=self.reviewer.rpc.total)
