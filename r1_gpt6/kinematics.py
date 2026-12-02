"""Robot-only candidate preview and local world-space TCP correction."""

import numpy as np
from scipy.optimize import least_squares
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

    def solve(self, target, reference):
        goal = transform(target["position"], target["quaternion_wxyz"])
        # Stay near the R1 branch for edits and near the last command for recovery.
        low = np.maximum(self.limits[:, 0], reference - 0.35)
        high = np.minimum(self.limits[:, 1], reference + 0.35)
        q = np.clip(reference, low, high)
        fit = least_squares(
            lambda x: error(goal, self.fk(x)), q, bounds=(low, high), jac="3-point", diff_step=1e-4, max_nfev=100
        )
        residual = error(goal, self.fk(fit.x))
        if not fit.success or np.linalg.norm(residual[:3]) > 0.004 or np.linalg.norm(residual[3:]) > 0.035:
            raise ValueError("Requested local TCP correction is unreachable within tolerance")
        return fit.x
