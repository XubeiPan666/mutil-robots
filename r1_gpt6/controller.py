"""Review a pair of R1 proposals at the same simulation instant."""

import json
import uuid

import numpy as np

from .kinematics import RobotArm
from .reviewer import png
from .upstream.action_edit_kinematics import edited_targets, pose
from .upstream.gate_assessment import validate_assessment
from .upstream.validation import validate_response

ARMS = ("left", "right")
CAMERAS = ("global_image", "image_agent0", "image_agent1")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


class InvalidPolicyDecision(ValueError):
    """A model response that cannot be executed under the experiment protocol."""


def apply_decision(req, decision, candidate, arms):
    """Validate the full review and prepare Cartesian goals for online execution."""
    mode, stage = decision["mode"], req["stage"]
    n = decision["steps"]
    behaviors = decision["arm_behavior"]
    phase = decision["next_phase"]
    if decision["request_id"] != req["request_id"]:
        raise ValueError("Stale review")
    if type(phase) is not int or phase not in req["phases"] or (stage != "schedule" and phase != req["current_phase"]):
        raise ValueError("Invalid phase selection")
    if mode not in ("student", "edit", "eef") or set(behaviors) != set(ARMS):
        raise ValueError("Invalid paired action decision")
    extended = "release_policy" in req
    cap = min(req["step_limits"][mode], len(candidate), req["remaining_waypoints"])
    if type(n) is not int or not 1 <= n <= cap:
        raise ValueError(f"Invalid review mode={mode} steps={n!r} effective_limit={cap}")
    if (req.get("release_policy") == "matched50" or (mode == "student" and req.get("release_policy") == "fixed50")) and n != cap:
        raise ValueError(f"Fixed approval must release {cap} waypoints")
    m = decision["correct_steps"] if extended else (0 if mode == "student" else n)
    if type(m) is not int or not (m == 0 if mode == "student" else 1 <= m <= n):
        raise ValueError("Expected zero corrected steps for student or 1..steps for edit/eef")
    if m > req.get("edit_limit", cap):
        raise ValueError("Correction exceeds assigned editable prefix")
    if any(b not in ("follow", "hold", "correct") for b in behaviors.values()):
        raise ValueError("Unknown arm behavior")
    if (mode == "student") != all(b == "follow" for b in behaviors.values()):
        raise ValueError("Inconsistent mode/arm behavior")
    if extended and mode != "student" and "correct" not in behaviors.values() and "hold" not in behaviors.values():
        raise ValueError("Missing intervention")
    validate_assessment(decision, req)
    output = candidate[:n].copy()
    corrections = {}
    for i, name in enumerate(ARMS):
        behavior = behaviors[name]
        local = {
            **decision,
            "mode": mode if behavior == "correct" else "student",
            "edit": decision["edit"][name],
            "target": decision["target"][name],
        }
        path = req["student_eef_trajectory"][name]
        local["steps"] = m if behavior == "correct" else n
        validate_response(local, {**req, "current_eef": req["current_eef"][name], "student_eef_trajectory": path},
                          cap=cap if extended else None)
        if stage == "observe" or behavior == "follow":
            continue
        arm = arms[i]
        joint = output[:m, i * 8 : i * 8 + 7]
        grip = output[:m, i * 8 + 7]
        if behavior == "hold":
            joint[:] = arm.q[:7]
            grip[:] = req["previous_gripper_command"][name]
        elif mode == "edit":
            corrections[i] = (arm, edited_targets(path, m, local["edit"]))
            if local["edit"]["gripper"] != "keep":
                grip[:] = -1 if local["edit"]["gripper"] == "closed" else 1
        else:
            corrections[i] = (arm, [local["target"]] * m)
            grip[:] = -1 if local["target"]["gripper_closed"] else 1
    if stage == "observe":
        return candidate[:req["remaining_waypoints"]], req["current_phase"], corrections
    return output, phase, corrections


class Coordinator:
    def __init__(self, stage, reviewer, directory, prefix, condition, seed, arm_factory=RobotArm, release_policy=None):
        self.stage = stage
        self.reviewer = reviewer
        self.directory = directory
        self.prefix = prefix
        self.condition = condition
        self.seed = seed
        self.arm_factory = arm_factory
        self.release_policy = release_policy
        self.edit_limit = None
        self.record_baseline = False
        self.previous = None
        self.previous_images = {}
        self.index = 0
        self.next_phase = None
        self.corrections = {}

    def select(self, planner, example, candidate, phase, phases, remaining=1500, *,
               sim_step=0, max_sim_steps=4000, control_freq=20):
        candidate = np.asarray(candidate)
        if candidate.shape != (50, 16) or not np.isfinite(candidate).all():
            raise ValueError("Expected a finite absolute R1 action chunk (50, 16)")
        if self.stage == "baseline":
            if self.record_baseline:
                folder = self.directory / f"decision_{self.index:04d}"
                folder.mkdir()
                np.save(folder / "r1.npy", candidate)
                write_json(folder / "request.json", dict(sim_step=sim_step, phase=phase, prompt=example["task"]))
                self.selected = candidate[:remaining]
                self.previous = {}
                self.index += 1
            return candidate[:remaining]
        if self.stage == "prefix":
            return candidate[: min(self.prefix, remaining)]
        folder = self.directory / f"decision_{self.index:04d}"
        folder.mkdir()
        arms = [self.arm_factory(planner.planner[i], planner.env_agent[i]) for i in range(2)]
        h = min(15, remaining, len(candidate))
        left, right = example["task"].split("|", 1)
        request = dict(
            request_id=uuid.uuid4().hex,
            step_id=self.index,
            stage=self.stage,
            task="stack cubes",
            condition=self.condition,
            seed=self.seed,
            current_phase=phase,
            phases=phases,
            prompt=example["task"],
            prefix_cap=h,
            remaining_waypoints=remaining,
            step_limits={"student": h, "edit": min(5, h), "eef": min(5, h)},
            arm_ids={"left": "panda-0", "right": "panda-1"},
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
        if self.release_policy:
            full = min(len(candidate), remaining)
            student = h if self.release_policy == "dynamic15" else full
            request.update(release_policy=self.release_policy, prefix_cap=full,
                           step_limits={"student": student, "edit": full, "eef": full})
        if self.edit_limit is not None:
            request["edit_limit"] = min(self.edit_limit, request["prefix_cap"])
        for i, name in enumerate(ARMS):
            request["current_state"][name] = arms[i].q.tolist()
            request["previous_gripper_command"][name] = float(example[f"gripper_position_agent{i}"])
            request["current_eef"][name] = pose(arms[i].measured)
            request["student_eef_trajectory"][name] = arms[i].preview(candidate[:, i * 8 : i * 8 + 8])
        images = {key: png(example[key]) for key in CAMERAS}
        for key, data in images.items():
            (folder / (key + ".png")).write_bytes(data)
        write_json(folder / "request.json", request)
        np.save(folder / "r1.npy", candidate)
        payload = {"previous_" + k: v for k, v in self.previous_images.items()}
        payload.update({"current_" + k: v for k, v in images.items()})
        decision = self.reviewer.review(request, payload)
        write_json(folder / "review.json", decision)
        try:
            selected, self.next_phase, self.corrections = apply_decision(request, decision, candidate, arms)
        except (ValueError, KeyError, TypeError) as exc:
            raise InvalidPolicyDecision(str(exc)) from exc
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
            review_mode=decision["mode"],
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
        if self.corrections or self.record_baseline:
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
