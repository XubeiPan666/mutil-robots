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


def apply_decision(req, decision, candidate, arms):
    """Return synchronized absolute joint targets and the next prompt phase."""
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
    if type(n) is not int or not 1 <= n <= req["prefix_cap"] or (mode != "student" and n > 5):
        raise ValueError("Invalid prefix length")
    if any(b not in ("follow", "hold", "correct") for b in behaviors.values()):
        raise ValueError("Unknown arm behavior")
    if (mode == "student") != all(b == "follow" for b in behaviors.values()):
        raise ValueError("Inconsistent mode/arm behavior")
    validate_assessment(decision, req)
    output = candidate[:n].copy()
    for i, name in enumerate(ARMS):
        behavior = behaviors[name]
        local = {
            **decision,
            "mode": mode if behavior == "correct" else "student",
            "edit": decision["edit"][name],
            "target": decision["target"][name],
        }
        path = req["student_eef_trajectory"][name]
        validate_response(local, {**req, "current_eef": req["current_eef"][name], "student_eef_trajectory": path})
        if stage == "observe" or behavior == "follow":
            continue
        arm = arms[i]
        joint = output[:, i * 8 : i * 8 + 7]
        grip = output[:, i * 8 + 7]
        if behavior == "hold":
            joint[:] = arm.q[:7]
            grip[:] = req["previous_gripper_command"][name]
        elif mode == "edit":
            for j, target in enumerate(edited_targets(path, n, local["edit"])):
                joint[j] = arm.solve(target, joint[j])
            if local["edit"]["gripper"] != "keep":
                grip[:] = -1 if local["edit"]["gripper"] == "closed" else 1
        else:
            joint[:] = arm.solve(local["target"], arm.q[:7])
            grip[:] = -1 if local["target"]["gripper_closed"] else 1
    if stage == "observe":
        return candidate, req["current_phase"]
    return output, phase


class Coordinator:
    def __init__(self, stage, reviewer, directory, prefix, condition, seed, arm_factory=RobotArm):
        self.stage = stage
        self.reviewer = reviewer
        self.directory = directory
        self.prefix = prefix
        self.condition = condition
        self.seed = seed
        self.arm_factory = arm_factory
        self.previous = None
        self.previous_images = {}
        self.index = 0
        self.next_phase = None

    def select(self, planner, example, candidate, phase, phases, remaining=1500):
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
        candidate = candidate[:remaining]
        h = min(self.prefix, len(candidate))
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
            previous=self.previous,
            current_state={},
            previous_gripper_command={},
            current_eef={},
            student_eef_trajectory={},
        )
        for i, name in enumerate(ARMS):
            request["current_state"][name] = arms[i].q.tolist()
            request["previous_gripper_command"][name] = float(example[f"gripper_position_agent{i}"])
            request["current_eef"][name] = pose(arms[i].measured)
            # Observe executes all 50; the teacher can inspect the entire deployed trajectory.
            length = len(candidate) if self.stage == "observe" else h
            request["student_eef_trajectory"][name] = arms[i].preview(candidate[:length, i * 8 : i * 8 + 8])
        images = {key: png(example[key]) for key in CAMERAS}
        for key, data in images.items():
            (folder / (key + ".png")).write_bytes(data)
        write_json(folder / "request.json", request)
        np.save(folder / "r1.npy", candidate)
        payload = {"previous_" + k: v for k, v in self.previous_images.items()}
        payload.update(images)
        decision = self.reviewer.review(request, payload)
        write_json(folder / "review.json", decision)
        selected, self.next_phase = apply_decision(request, decision, candidate, arms)
        np.save(folder / "selected.npy", selected)
        self.previous = dict(
            current_state=request["current_state"],
            phase=phase,
            prompt=request["prompt"],
            selected_grippers=selected[:, [7, 15]].tolist(),
            selected_steps=len(selected),
            source=self.stage,
            review_mode=decision["mode"],
        )
        self.previous_images = images
        self.index += 1
        return selected

    def record_execution(self, waypoints, sim_steps, ended, last0, last1):
        if self.previous is None:
            return
        result = dict(
            waypoints_started=waypoints,
            simulation_steps=sim_steps,
            episode_ended=ended,
            last_command=[np.asarray(last0).tolist(), np.asarray(last1).tolist()],
        )
        write_json(self.directory / f"decision_{self.index - 1:04d}" / "execution.json", result)
        self.previous["execution"] = result
