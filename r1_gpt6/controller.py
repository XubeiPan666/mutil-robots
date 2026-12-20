"""Review a pair of R1 proposals at the same simulation instant."""

import json
import uuid

import numpy as np

from .kinematics import RobotArm
from .reviewer import png, review_prompt
from .upstream.action_edit_kinematics import edited_targets, pose
from .upstream.gate_assessment import validate_assessment
from .upstream.validation import validate_response

ARMS = ("left", "right")
PLANNING_STAGES = ("plan_correct", "plan_only")
CAMERAS = ("global_image", "image_agent0", "image_agent1")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def apply_decision(req, decision, candidate, arms, *, arm_names=ARMS):
    """Validate the full review and prepare Cartesian goals for online execution."""
    mode, stage = decision["mode"], req["stage"]
    n = decision["steps"]
    behaviors = decision["arm_behavior"]
    phase = decision.get("next_phase")
    if decision["request_id"] != req["request_id"]:
        raise ValueError("Stale review")
    if stage == "plan_correct":
        if "next_phase" in decision:
            raise ValueError("Review cannot schedule the next action")
    elif type(phase) is not int or phase not in req["phases"] or (stage != "schedule" and phase != req["current_phase"]):
        raise ValueError("Invalid phase selection")
    if len(arms) != len(arm_names) or candidate.shape[1] != 8 * len(arm_names):
        raise ValueError("Candidate and robot layouts must agree")
    if mode not in ("student", "edit", "eef") or set(behaviors) != set(arm_names):
        raise ValueError("Invalid paired action decision")
    matched = req.get("release_policy") == "matched50"
    # ACG now gives every review the complete 50-point R1 proposal. GPT may
    # choose any execution prefix up to the remaining proposal length.
    limit = 50
    cap = min(limit, len(candidate), req["remaining_waypoints"])
    if type(n) is not int or not 1 <= n <= cap:
        raise ValueError(f"Invalid review mode={mode} steps={n!r} effective_limit={cap}")
    corrected = decision.get("correct_steps") if matched else (0 if mode == "student" else n)
    if matched and n != cap:
        raise ValueError(f"Matched release requires exactly {cap} waypoints")
    if type(corrected) is not int or not (corrected == 0 if mode == "student" else 1 <= corrected <= n):
        raise ValueError("Expected zero corrected steps for student or 1..steps for edit/eef")
    if any(b not in ("follow", "hold", "correct") for b in behaviors.values()):
        raise ValueError("Unknown arm behavior")
    # Older GPT replies occasionally combine a global mode with incompatible
    # per-arm behavior fields. Normalize the global mode to the arm behavior
    # instead of discarding the whole episode or silently ignoring an edit.
    all_follow = all(b == "follow" for b in behaviors.values())
    if mode == "student" and not all_follow:
        mode = "edit"
        decision = {**decision, "mode": mode}
        corrected = n
    elif mode in ("edit", "eef") and all_follow:
        mode = "student"
        decision = {**decision, "mode": mode}
        corrected = 0
    validate_assessment(decision, req)
    output = candidate[:n].copy()
    corrections = {}
    for i, name in enumerate(arm_names):
        behavior = behaviors[name]
        local = {
            **decision,
            "mode": mode if behavior == "correct" else "student",
            "edit": decision["edit"][name],
            "target": decision["target"][name],
        }
        path = req["student_eef_trajectory"][name]
        local["steps"] = corrected if behavior == "correct" else n
        validate_response(
            local, {**req, "current_eef": req["current_eef"][name], "student_eef_trajectory": path},
            cap=cap,
        )
        if stage == "observe" or behavior == "follow":
            continue
        arm = arms[i]
        joint = output[:corrected, i * 8 : i * 8 + 7]
        grip = output[:corrected, i * 8 + 7]
        if behavior == "hold":
            joint[:] = arm.q[:7]
            grip[:] = req["previous_gripper_command"][name]
        elif mode == "edit":
            corrections[i] = (arm, edited_targets(path, corrected, local["edit"], cap=cap))
            if local["edit"]["gripper"] != "keep":
                grip[:] = -1 if local["edit"]["gripper"] == "closed" else 1
        else:
            corrections[i] = (arm, [local["target"]] * corrected)
            grip[:] = -1 if local["target"]["gripper_closed"] else 1
    if stage == "observe":
        return candidate[:req["remaining_waypoints"]], req["current_phase"], corrections
    return output, phase, corrections


# Independent choices, with the same wording as the benchmark's atomic instructions.
ACG_COMMANDS = {
    "stack_bowls": {
        "left": ["Pick up the bowl.", "Place the bowl on the plate on the left.", "Place the bowl on the plate on the right.", "Recover.", "Wait for the other robots.", "Wait for the other robot."],
        "right": ["Pick up the bowl.", "Place the bowl on the plate on the left.", "Place the bowl on the plate on the right.", "Recover.", "Wait for the other robots.", "Wait for the other robot."],
    },
    "stack_cubes": {
        "left": ["Pick up the blue cube.", "Pick up the green cube.", "Place the blue cube on the target.", "Place the green cube on the target.", "Recover.", "Wait for the other robots.", "Wait for the other robot."],
        "right": ["Pick up the blue cube.", "Pick up the green cube.", "Place the blue cube on the target.", "Place the green cube on the target.", "Recover.", "Wait for the other robots.", "Wait for the other robot."],
    },
    "push_cubes": {
        "left": ["Move to the blue cube.", "Move to the green cube.", "Push the blue cube to the target.", "Push the green cube to the target.", "Wait for the other robots.", "Wait for the other robot."],
        "right": ["Move to the blue cube.", "Move to the green cube.", "Push the blue cube to the target.", "Push the green cube to the target.", "Wait for the other robots.", "Wait for the other robot."],
    },
    "place_burger_fries": {
        "left": ["Pick up the burger.", "Pick up the fries.", "Place the burger on the plate on the left.", "Place the fries on the plate on the right.", "Recover.", "Wait for the other robots.", "Wait for the other robot."],
        "right": ["Pick up the burger.", "Pick up the fries.", "Place the burger on the plate on the left.", "Place the fries on the plate on the right.", "Recover.", "Wait for the other robots.", "Wait for the other robot."],
    },
    "place_can_basket": {
        "left": ["Pick up the can.", "Place the can into the basket.", "Recover.", "Wait for the other robot."],
        "right": ["Pick up the basket.", "Hold the basket in position.", "Recover.", "Wait for the other robot."],
    },
    "place_object_cabinet": {
        "left": ["Pick up the green box.", "Place the green box in the drawer.", "Recover.", "Wait for the other robot."],
        "right": ["Grab the drawer handle.", "Pull the drawer open.", "Hold the drawer open.", "Recover.", "Wait for the other robot."],
    },
    "place_cube_in_bowl": {
        "left": ["Pick up the cube.", "Place the cube inside the bowl.", "Recover.", "Wait for the other robot."],
        "right": ["Pick up the bowl.", "Place the bowl on the tray in the center.", "Recover.", "Wait for the other robot."],
    },
    "place_object_bowl_cabinet": {
        "left": ["Pick up the bowl.", "Place the bowl in the drawer.", "Recover.", "Wait for the other robot."],
        "right": ["Grab the drawer handle.", "Pull the drawer open.", "Hold the drawer open.", "Recover.", "Wait for the other robot."],
    },
}

TASK_GOALS = {
    "stack_bowls": (
        "Success means both bowls are stably placed on their assigned plates, with no bowl left in a gripper."
    ),
    "stack_cubes": "Success means both cubes are stably placed on the target stack in the required order.",
    "push_cubes": "Success means both cubes have been pushed to their marked target regions.",
    "place_burger_fries": "Success means the burger and fries are stably placed on their assigned plates.",
    "place_can_basket": (
        "Success means the can is inside the basket while the basket is held or stabilized by the other arm."
    ),
    "place_object_cabinet": "Success means the drawer is open and the green box is inside the drawer.",
    "place_cube_in_bowl": "Success means the cube is inside the bowl and the bowl is on the center tray.",
    "place_object_bowl_cabinet": "Success means the drawer is open and the bowl is inside the drawer.",
}

CONDITION_RULES = {
    "indomain": (
        "Evaluation condition: use the task's original in-domain object/order semantics. "
        "This describes the required outcome, not a fixed execution script. You may choose "
        "any valid atomic instruction at each observation."
    ),
    "reorder": (
        "Evaluation condition: the required object/order is reversed relative to the in-domain "
        "condition. The final behavior must satisfy that reversed order, but you may freely "
        "plan and retry atomic instructions."
    ),
    "sync": (
        "Evaluation condition: the relevant two-arm pickup/release events must be synchronized. "
        "The condition is a success requirement, not a prescribed phase schedule. Plan freely "
        "while keeping both arms coordinated."
    ),
    "syncreorder": (
        "Evaluation condition: use the reversed object/order semantics and satisfy the synchronized "
        "pickup/release requirements. These are public task requirements, not a fixed action script."
    ),
}


def condition_rules(condition):
    return CONDITION_RULES.get(condition, "Follow the supplied task-specific phase instructions exactly.")


class Coordinator:
    def __init__(self, stage, reviewer, directory, prefix, condition, seed, arm_factory=RobotArm, *, release_policy=None):
        self.stage = stage
        self.reviewer = reviewer
        self.directory = directory
        self.prefix = prefix
        self.condition = condition
        self.release_policy = release_policy
        # plan_correct is the free-planning experiment. GPT receives the public
        # goal and condition, but no externally imposed phase table.
        self.free_planning = stage == "plan_correct"
        # New ACG runs use the same per-arm adaptive review contract as
        # RoboFactory. Legacy observe, plan-only and matched50 runs keep their
        # old contract so their archived outputs remain readable.
        self.adaptive_schema = (stage in ("correct", "plan_correct", "schedule")
                                and release_policy != "matched50")
        self.task = "stack_cubes"
        self.seed = seed
        self.arm_factory = arm_factory
        self.previous = None
        self.previous_images = {}
        self.index = 0
        self.next_phase = None
        self.corrections = {}

    def plan_instructions(self, planner, example, sim_step, max_sim_steps, *, current_phase=None, phases=None):
        """Ask GPT before each R1 call with the active benchmark condition and phase contract."""
        if self.task not in ACG_COMMANDS or self.stage not in PLANNING_STAGES:
            raise ValueError(f"Unsupported instruction planning task: {self.task}")
        commands = ACG_COMMANDS[self.task]
        folder = self.directory / f"decision_{self.index:04d}"
        folder.mkdir()
        robot = {}
        for i, name in enumerate(ARMS):
            arm = self.arm_factory(planner.planner[i], planner.env_agent[i])
            robot[name] = dict(id=f"panda-{i}", joints_and_fingers=arm.q.tolist(),
                               tcp=pose(arm.measured), last_gripper_command=float(example[f"gripper_position_agent{i}"]))
        request = dict(
            operation="PLAN", request_id=uuid.uuid4().hex, step_id=self.index,
            goal=TASK_GOALS[self.task],
            condition=self.condition,
            condition_rules=condition_rules(self.condition),
            planning_mode="free" if self.free_planning else "phase_guided",
            guidance=("Choose one instruction per arm for R1 now. Check actual object motion and grasp from "
                      "images, not commands alone. Repeat or retry earlier actions when needed. A released "
                      "object may have fallen outside. Recover means withdraw the arm. Explain briefly. "
                      "Use only the listed atomic instructions. Treat the goal and condition_rules as public "
                      "success requirements. Plan freely from the observations and do not follow a hidden "
                      "phase schedule."),
            choices=commands, robots=robot, sim_step=sim_step, max_sim_steps=max_sim_steps,
            previous=self.previous,
        )
        fields = {name: {"type": "string", "enum": values} for name, values in commands.items()}
        fields.update(request_id={"type": "string", "enum": [request["request_id"]]}, reason={"type": "string"})
        schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
        images = {"previous_" + k: v for k, v in self.previous_images.items()}
        for key in CAMERAS:
            images["current_" + key] = png(example[key])
            (folder / (key + ".png")).write_bytes(images["current_" + key])
        write_json(folder / "plan_request.json", request)
        plan = self.reviewer.review_content(json.dumps(request, allow_nan=False), images, schema)
        write_json(folder / "plan.json", plan)
        if (plan.get("request_id") != request["request_id"] or not isinstance(plan.get("reason"), str)
                or any(plan.get(name) not in commands[name] for name in ARMS)):
            raise ValueError("Invalid or stale GPT instruction plan")
        prompt = f"{plan['left']} | {plan['right']}"
        if self.stage == "plan_only":
            self.previous_images = {key: images["current_" + key] for key in CAMERAS}
            self.previous = dict(
                current_state={name: robot[name]["joints_and_fingers"] for name in ARMS},
                current_eef={name: robot[name]["tcp"] for name in ARMS},
                prompt=prompt,
                source=self.stage,
            )
        return prompt

    def needs_r1(self):
        return True

    def select(self, planner, example, candidate, phase, phases, remaining=1500, *,
               sim_step=0, max_sim_steps=4000, control_freq=20):
        candidate = np.asarray(candidate)
        if candidate.shape != (50, 16) or not np.isfinite(candidate).all():
            raise ValueError("Expected a finite absolute R1 action chunk (50, 16)")
        if self.stage == "baseline":
            return candidate[:remaining]
        if self.stage == "prefix":
            return candidate[: min(self.prefix, remaining)]
        folder = self.directory / f"decision_{self.index:04d}"
        if self.stage == "plan_only":
            # Do not preview or send the R1 trajectory to GPT in this ablation.
            if self.previous is None or self.previous["prompt"] != example["task"] or "execution" in self.previous:
                raise ValueError("A fresh GPT instruction pair is required before R1 execution")
            self.selected = candidate[:remaining]
            self.previous["selected_steps"] = len(self.selected)
            np.save(folder / "r1.npy", candidate)
            self.index += 1
            return self.selected
        if self.stage != "plan_correct":
            folder.mkdir()
        arms = [self.arm_factory(planner.planner[i], planner.env_agent[i]) for i in range(2)]
        h = min(50, remaining, len(candidate))
        left, right = example["task"].split("|", 1)
        request = dict(
            request_id=uuid.uuid4().hex,
            step_id=self.index,
            stage="plan_correct" if self.adaptive_schema else self.stage,
            task=self.task.replace("_", " "),
            condition=self.condition,
            condition_rules=condition_rules(self.condition),
            planning_mode="free" if self.free_planning else "phase_guided",
            seed=self.seed,
            prompt=example["task"],
            prefix_cap=h,
            remaining_waypoints=remaining,
            step_limits={"student": h, "edit": h, "eef": h},
            arm_ids={"left": "panda-0", "right": "panda-1"},
            arm_order=["left", "right"],
            instructions={"left": left.strip(), "right": right.strip()},
            sim_step=sim_step,
            max_sim_steps=max_sim_steps,
            remaining_sim_steps=max_sim_steps - sim_step,
            control_dt=1 / control_freq,
            sim_time_s=sim_step / control_freq,
            previous=self.previous,
            current_state={},
            previous_gripper_command={},
            current_eef={},
            student_eef_trajectory={},
        )
        if not self.free_planning:
            request.update(current_phase=phase, phases=phases)
        if self.release_policy == "matched50":
            cap = min(50, remaining, len(candidate))
            request.update(release_policy=self.release_policy, prefix_cap=cap,
                           step_limits=dict(student=cap, edit=cap, eef=cap))
        if self.adaptive_schema:
            request["release_policy"] = "adaptive"
        for i, name in enumerate(ARMS):
            request["current_state"][name] = arms[i].q.tolist()
            request["previous_gripper_command"][name] = float(example[f"gripper_position_agent{i}"])
            request["current_eef"][name] = pose(arms[i].measured)
            request["student_eef_trajectory"][name] = arms[i].preview(candidate[:, i * 8 : i * 8 + 8])
        images = {key: png(example[key]) for key in CAMERAS}
        if self.stage != "plan_correct":
            for key, data in images.items():
                (folder / (key + ".png")).write_bytes(data)
        write_json(folder / "request.json", request)
        np.save(folder / "r1.npy", candidate)
        payload = {"previous_" + k: v for k, v in self.previous_images.items()}
        payload.update({"current_" + k: v for k, v in images.items()})
        if self.adaptive_schema:
            from .robofactory import adaptive
            decision = self.reviewer.review_content(
                review_prompt(request), payload, adaptive.schema(request))
            selected, self.corrections = adaptive.select(
                request, decision, candidate.reshape(50, 2, 8), arms)
            selected = selected.reshape(len(selected), 16)
            self.next_phase = phase
        else:
            decision = self.reviewer.review(request, payload)
            selected, self.next_phase, self.corrections = apply_decision(request, decision, candidate, arms)
        write_json(folder / "review.json", decision)
        self.selected = selected
        if not self.corrections:
            np.save(folder / "selected.npy", selected)
        self.previous = dict(
            current_state=request["current_state"],
            phase=phase,
            prompt=request["prompt"],
            current_eef=request["current_eef"],
            review=decision,
            selected_steps=len(selected),
            source=self.stage,
            review_mode=(decision.get("mode") or
                         {name: action["mode"] for name, action in decision.get("arms", {}).items()}),
        )
        self.previous_images = images
        self.index += 1
        return selected

    def resolve_waypoint(self, index, measured_joints):
        """Fill only the corrected joint slots, immediately before this waypoint runs."""
        for i, (arm, targets) in self.corrections.items():
            if index < len(targets):
                self.selected[index, i * 8 : i * 8 + 7] = arm.bounded_step(targets[index], measured_joints[i])

    def record_execution(self, waypoints, sim_steps, ended, last0, last1, grippers, success, terminated, truncated):
        if self.previous is None:
            return
        if self.corrections or self.stage == "plan_only":
            np.save(self.directory / f"decision_{self.index - 1:04d}" / "selected.npy", self.selected[:waypoints])
        result = dict(
            waypoints_started=waypoints,
            simulation_steps=sim_steps,
            episode_ended=ended,
            success=success,
            terminated=terminated,
            truncated=truncated,
            executed_gripper_commands=grippers,
            last_command={"left": np.asarray(last0).tolist(), "right": np.asarray(last1).tolist()},
        )
        write_json(self.directory / f"decision_{self.index - 1:04d}" / "execution.json", result)
        self.previous["execution"] = result
