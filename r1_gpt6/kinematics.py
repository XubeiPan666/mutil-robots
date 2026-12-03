"""Robot-only candidate preview and local world-space TCP correction."""

import numpy as np
from scipy.spatial.transform import Rotation

from .upstream.action_edit_kinematics import pose, transform


def matrix(value):
    if hasattr(value, "p"):
        return transform(np.asarray(value.p).reshape(3), np.asarray(value.q).reshape(4))
    vector = np.asarray(value).reshape(7)
    return transform(vector[:3], vector[3:])


def error(target, actual):
    rotation = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T)
    return np.r_[target[:3, 3] - actual[:3, 3], rotation.as_rotvec()]


class RobotArm:
    def __init__(self, planner, agent):
        self.planner = planner
        self.q = np.asarray(agent.robot.get_qpos(), dtype=float).reshape(9)
        self.base = matrix(agent.robot.pose)
        self.limits = np.asarray(planner.joint_limits, dtype=float)[:7]
        self.measured = matrix(agent.tcp.pose)
        discrepancy = error(self.measured, self.fk(self.q[:7]))
        if np.linalg.norm(discrepancy[:3]) > 0.01 or np.linalg.norm(discrepancy[3:]) > 0.05:
            raise ValueError("Simulated TCP and planner world-frame FK disagree")

    def fk(self, joints):
        model = self.planner.pinocchio_model
        model.compute_forward_kinematics(np.r_[joints, self.q[7:]])
        return self.base @ matrix(model.get_link_pose(self.planner.move_group_link_id))

    def preview(self, actions):
        return [
            dict(**pose(self.fk(row[:7])), gripper_closed=bool(row[7] < 0), gripper_command=float(row[7]))
            for row in actions
        ]

    def bounded_step(self, target, measured_joints):
        """One RoboDojo damped-Jacobian update from the measured Panda joints."""
        q = np.asarray(measured_joints, dtype=float)
        goal = transform(target["position"], target["quaternion_wxyz"])
        now = self.fk(q)
        delta_pose = error(goal, now)
        for part, cap in ((delta_pose[:3], 0.02), (delta_pose[3:], 0.1)):
            part *= min(1.0, cap / max(np.linalg.norm(part), 1e-12))
        jac = np.empty((6, len(q)))
        for i in range(len(q)):
            shifted = q.copy()
            shifted[i] += 1e-5
            jac[:, i] = error(self.fk(shifted), now) / 1e-5
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.05**2 * np.eye(6), delta_pose)
        low = np.maximum(self.limits[:, 0], q - 0.05)
        high = np.minimum(self.limits[:, 1], q + 0.05)
        if np.any(low > high) or not np.isfinite(delta).all():
            raise ValueError("No finite joint command within the bounded correction interval")
        return np.clip(q + delta, low, high)
