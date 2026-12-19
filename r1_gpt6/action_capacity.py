"""Matched-horizon stack-cubes experiment, with explicit paired Cartesian samples."""

import base64
import json

import numpy as np

from .controller import ARMS, CAMERAS, Coordinator, InvalidPolicyDecision, write_json
from .reviewer import png
from .upstream.action_edit_kinematics import pose


GENERATE = """You control two simulated Panda arms stacking cubes. Follow the supplied stage
instructions. Left denotes panda-0, right panda-1. Plan from the three camera views and
measured robot state. All absolute TCP positions are in world metres, quaternions are
w,x,y,z and unit length. Gripper command -1 closes and +1 opens. Return an explicit
sequence of paired absolute TCP targets, one numeric row per waypoint, in chronological
order. Each row is [lx,ly,lz,lw,lqx,lqy,lqz,left_gripper,rx,ry,rz,rw,rqx,rqy,rqz,right_gripper].
Use a smooth approach, grasp, lift or release as appropriate. A waiting arm may repeat
its measured pose. The optional prefix runs immediately before your first row,
without an intervening observation. There is no suffix after your plan. Do not use tools."""


class GenerationController(Coordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefix_length = 0
        self.plan_length = 50
        self.execute_length = 50

    def needs_r1(self):
        return self.stage == "continue10" or (self.stage == "initial10" and self.index == 0)

    def select(self, planner, example, candidate, phase, phases, remaining, *,
               sim_step, max_sim_steps, control_freq):
        h = min(remaining, self.plan_length)
        released = min(h, self.execute_length)
        prefix = min(10, h) if self.needs_r1() else 0
        self.prefix_length = prefix
        if (candidate is None) != (prefix == 0):
            raise ValueError("Incorrect R1 visibility for this experiment")
        folder = self.directory / f"decision_{self.index:04d}"
        folder.mkdir()
        arms = [self.arm_factory(planner.planner[i], planner.env_agent[i]) for i in range(2)]
        targets = np.zeros((h, 16), dtype=float)
        req = dict(task="stack cubes", phase=phase, prompt=example["task"], arm_ids=dict(zip(ARMS, ("panda-0","panda-1"))),
                   sim_step=sim_step, max_sim_steps=max_sim_steps, control_dt=1/control_freq,
                   previous=self.previous, current_state={}, current_eef={}, grippers={},
                   prefix_length=prefix, generate_points=h-prefix)
        if prefix:
            targets[:prefix] = candidate[:prefix]
            req["prefix"] = {}
            np.save(folder / "r1_prefix.npy", targets[:prefix])
        for i, (name, arm) in enumerate(zip(ARMS, arms)):
            req["current_state"][name] = arm.q.tolist()
            req["current_eef"][name] = pose(arm.measured)
            req["grippers"][name] = float(example[f"gripper_position_agent{i}"])
            if prefix:
                req["prefix"][name] = arm.preview(targets[:prefix, i*8:i*8+8])
        write_json(folder / "request.json", req)
        images = {key: png(example[key]) for key in CAMERAS}
        content = [{"type":"text","text":json.dumps(req, allow_nan=False)}]
        for tag, camera_set in (("previous",self.previous_images),("current",images)):
            for key, data in camera_set.items():
                content.extend([{"type":"text","text":tag+"_"+key},{"type":"image","url":
                    "data:image/png;base64,"+base64.b64encode(data).decode("ascii")}])
                if tag == "current":
                    (folder/(key+".png")).write_bytes(data)
        n = h-prefix
        self.corrections = {}
        if n:
            row = {"type":"array","minItems":16,"maxItems":16,"items":{"type":"number"}}
            schema = {"type":"object","additionalProperties":False,"required":["points"],"properties":{
                "points":{"type":"array","minItems":n,"maxItems":n,"items":row}}}
            response = self.reviewer.review_content(content, schema)
            write_json(folder/"review.json", response)
            rows = np.asarray(response["points"], dtype=float)
            if rows.shape != (n,16) or not np.isfinite(rows).all():
                raise InvalidPolicyDecision("Invalid generated paired trajectory")
            for i, arm in enumerate(arms):
                side = rows[:,i*8:i*8+8]
                norms = np.linalg.norm(side[:,3:7], axis=1)
                if np.any(abs(norms-1) > 0.03) or np.any(abs(side[:,7]) > 1):
                    raise InvalidPolicyDecision("Invalid generated quaternion or gripper")
                poses = [dict(position=v[:3].tolist(),quaternion_wxyz=(v[3:7]/norm).tolist())
                         for v,norm in zip(side,norms)]
                self.corrections[i] = (arm, poses)
                targets[prefix:,i*8+7] = side[:,7]
        self.selected = targets[:released]
        self.previous = {"phase":phase,"prompt":example["task"],"current_state":req["current_state"],
                         "current_eef":req["current_eef"],"selected_steps":released}
        self.previous_images = images
        self.index += 1
        return self.selected

    def resolve_waypoint(self, index, measured_joints):
        if index < self.prefix_length:
            return
        for i, (arm, goals) in self.corrections.items():
            self.selected[index,i*8:i*8+7] = arm.bounded_step(goals[index-self.prefix_length], measured_joints[i])
