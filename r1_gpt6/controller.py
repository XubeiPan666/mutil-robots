"""Review a pair of R1 proposals at the same simulation instant."""

import json
import math
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import RobotArm
from .reviewer import png
from .upstream.action_edit_kinematics import edited_targets, pose
from .upstream.gate_assessment import validate_assessment
from .upstream.validation import validate_response

ARMS = ("left", "right")
CAMERAS = ("global_image", "image_agent0", "image_agent1")
MAX_TRANSLATION_M = 0.05


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def _limit_translation(local, current_eef):
    """Scale an arm-local command without modifying the raw review."""
    if local["mode"] == "edit":
        section, key = "edit", "delta_position"
        origin = np.zeros(3)
    else:
        section, key = "target", "position"
        origin = np.asarray(current_eef["position"], dtype=float)
    value = np.asarray(local[section][key], dtype=float)
    if value.shape != (3,) or origin.shape != (3,) or not np.isfinite([value, origin]).all():
        raise ValueError("Finite 3D translation required")
    delta = value - origin
    distance = math.hypot(*delta)
    if not math.isfinite(distance):
        raise ValueError("Non-finite translation distance")
    if distance <= MAX_TRANSLATION_M:
        return None
    scale = MAX_TRANSLATION_M / distance
    limited = (origin + delta * scale).tolist()
    local[section] = {**local[section], key: limited}
    return dict(mode=local["mode"], requested_distance_m=distance, limited_distance_m=MAX_TRANSLATION_M,
                scale=scale, field=key, requested=value.tolist(), limited=limited)


def _resolve_eef_orientation(target, current_eef):
    """Resolve once against the arm's measured pose, before executing the prefix."""
    if set(target) != {"position", "gripper_closed", "orientation"}:
        raise ValueError("Matched EEF target requires position, gripper_closed and orientation")
    choice = target["orientation"]
    q = current_eef["quaternion_wxyz"]
    if isinstance(choice, dict) and set(choice) == {"delta_rotation_vector"}:
        vector = choice["delta_rotation_vector"]
        if (not isinstance(vector, list) or len(vector) != 3
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)):
            raise ValueError("Finite 3D rotation vector required")
        # Check before conversion: a multiple of 2 pi would otherwise look like zero.
        if math.hypot(*vector) > 0.35 + 1e-9:
            raise ValueError("Recovery EEF target exceeds 0.35 rad")
        current = Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])
        rotated = Rotation.from_rotvec(vector) * current
        q = rotated.as_quat()[[3, 0, 1, 2]].tolist()
    elif choice != "keep":
        raise ValueError("Expected keep or a relative delta_rotation_vector")
    return dict(position=target["position"], quaternion_wxyz=q, gripper_closed=target["gripper_closed"])


def apply_decision(req, decision, candidate, arms, *, translation_clamps=None):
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
    matched = req.get("release_policy") == "matched50"
    limit = 50 if matched else (15 if mode == "student" else 5)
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
    if (mode == "student") != all(b == "follow" for b in behaviors.values()):
        raise ValueError("Inconsistent mode/arm behavior")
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
        local["steps"] = corrected if behavior == "correct" else n
        if matched and stage == "correct" and local["mode"] in ("edit", "eef"):
            clamp = _limit_translation(local, req["current_eef"][name])
            if clamp is not None and translation_clamps is not None:
                translation_clamps[name] = clamp
            if local["mode"] == "eef":
                local["target"] = _resolve_eef_orientation(local["target"], req["current_eef"][name])
        validate_response(
            local, {**req, "current_eef": req["current_eef"][name], "student_eef_trajectory": path},
            cap=cap if matched else None,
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


class Coordinator:
    def __init__(self, stage, reviewer, directory, prefix, condition, seed, arm_factory=RobotArm, *, release_policy=None):
        self.stage = stage
        self.reviewer = reviewer
        self.directory = directory
        self.prefix = prefix
        self.condition = condition
        self.release_policy = release_policy
        self.task = "stack_cubes"
        self.seed = seed
        self.arm_factory = arm_factory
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
            task=self.task.replace("_", " "),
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
        if self.release_policy == "matched50":
            cap = min(50, remaining, len(candidate))
            request.update(release_policy=self.release_policy, prefix_cap=cap,
                           step_limits=dict(student=cap, edit=cap, eef=cap))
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
        clamps = {}
        try:
            selected, self.next_phase, self.corrections = apply_decision(
                request, decision, candidate, arms, translation_clamps=clamps
            )
        finally:
            if clamps:
                write_json(folder / "translation_clamps.json", clamps)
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
        if self.corrections:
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
