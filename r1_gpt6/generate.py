"""Generate paired Cartesian waypoints from ACG-Bench observations and instructions."""

import json

import numpy as np

from .controller import ARMS, CAMERAS, Coordinator, write_json
from .reviewer import png
from .upstream.action_edit_kinematics import pose


MAX_WAYPOINTS_PER_TURN = 50
GENERATION_TIMEOUT = 600
GENERATION_INSTRUCTIONS = """Control two simulated Panda arms in a manipulation task.
Follow the supplied current instruction for each arm. Left means panda-0 and right means
panda-1 regardless of the camera view. Plan from the provided images, robot measurements,
and execution history. Previous images were captured before the preceding action, and
current images show the state after its execution. Do not use tools.

Return JSON with a points array, choosing any number of points from 1 to max_points.
Choose a shorter trajectory when fresh observations would help. All returned waypoints
are scheduled for execution in order before the next observation, unless the episode ends.
Each waypoint is one row of 16 numbers:
[lx, ly, lz, lw, lqx, lqy, lqz, left_gripper, rx, ry, rz, rw, rqx, rqy, rqz, right_gripper].
Positions are absolute TCP positions in world metres. Orientations are unit quaternions
in wxyz order. Gripper commands range from -1 (closed) to +1 (open). Use a smooth path.
For a waiting arm, hold its measured pose and preserve its current gripper command.
"""


def generation_schema(cap):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["points"],
        "properties": {
            "points": {
                "type": "array",
                "minItems": 1,
                "maxItems": cap,
                "items": {"type": "array", "minItems": 16, "maxItems": 16, "items": {"type": "number"}},
            },
        },
    }


class GenerationController(Coordinator):
    def needs_r1(self):
        return False

    def select(self, planner, example, candidate, phase, phases, remaining, *,
               sim_step=0, max_sim_steps=4000, control_freq=20):
        if candidate is not None:
            raise ValueError("Pure GPT generation cannot receive candidate actions")
        cap = min(MAX_WAYPOINTS_PER_TURN, remaining)
        folder = self.directory / f"decision_{self.index:04d}"
        folder.mkdir()
        arms = [self.arm_factory(planner.planner[i], planner.env_agent[i]) for i in range(2)]
        left, right = example["task"].split("|", 1)
        instructions = {"left": left.strip(), "right": right.strip()}
        request = dict(
            step_id=self.index,
            task=self.task.replace("_", " "),
            current_phase=phase,
            arm_ids=dict(zip(ARMS, ("panda-0", "panda-1"))),
            instructions=instructions,
            max_points=cap,
            sim_step=sim_step,
            max_sim_steps=max_sim_steps,
            remaining_sim_steps=max_sim_steps - sim_step,
            remaining_waypoints=remaining,
            control_dt=1 / control_freq,
            sim_time_s=sim_step / control_freq,
            previous=self.previous,
            current_state={name: arm.q.tolist() for name, arm in zip(ARMS, arms)},
            current_eef={name: pose(arm.measured) for name, arm in zip(ARMS, arms)},
            previous_gripper_command={
                name: float(example[f"gripper_position_agent{i}"]) for i, name in enumerate(ARMS)
            },
        )
        images = {key: png(example[key]) for key in CAMERAS}
        for key, data in images.items():
            (folder / (key + ".png")).write_bytes(data)
        write_json(folder / "request.json", request)
        payload = {"previous_" + key: value for key, value in self.previous_images.items()}
        payload.update({"current_" + key: value for key, value in images.items()})
        response = self.reviewer.review_content(json.dumps(request, allow_nan=False), payload, generation_schema(cap))
        write_json(folder / "review.json", response)
        points = response["points"]
        if (
            not isinstance(points, list) or not 1 <= len(points) <= cap
            or any(not isinstance(row, list) or len(row) != 16
                   or any(type(value) not in (int, float) for value in row) for row in points)
        ):
            raise ValueError(f"Expected 1..{cap} paired Cartesian waypoints with 16 numbers each")
        rows = np.asarray(points, dtype=float)
        if not np.isfinite(rows).all():
            raise ValueError("Generated waypoints must be finite")
        self.selected = np.zeros_like(rows)
        self.corrections = {}
        for i, arm in enumerate(arms):
            start = i * 8
            side = rows[:, start:start + 8]
            norms = np.linalg.norm(side[:, 3:7], axis=1)
            if np.any(np.abs(norms - 1) > 0.03) or np.any(np.abs(side[:, 7]) > 1):
                raise ValueError("Invalid generated quaternion or gripper command")
            goals = [
                dict(position=row[:3].tolist(), quaternion_wxyz=(row[3:7] / norm).tolist())
                for row, norm in zip(side, norms)
            ]
            self.corrections[i] = (arm, goals)
            self.selected[:, start + 7] = side[:, 7]
        self.previous = {
            key: request[key] for key in ("current_state", "current_eef", "current_phase", "instructions")
        }
        self.previous["selected_steps"] = len(rows)
        self.previous_images = images
        self.index += 1
        return self.selected
