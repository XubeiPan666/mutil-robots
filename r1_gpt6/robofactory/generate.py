import numpy as np

from ..generate import generation_schema

PROMPT = """Control the simulated Panda arms jointly using only images, robot measurements
and execution history. Plan roles and phases yourself. Do not use tools. Camera agentN
corresponds to arm N. Previous images precede the last action, current images follow it.
Return points, 1 to max_points synchronized waypoints. Each row concatenates one
[x,y,z,qw,qx,qy,qz,gripper] per arm in arm_order. Absolute world TCP metres,
unit wxyz quaternion, gripper -1 closed to +1 open. Hold measured pose for idle arms.
All points execute before re-observing unless the episode ends. Use smooth paths.
Each point tracks the target by a bounded update (up to 2 cm, 0.1 rad, 0.05 rad per joint)
and may consume multiple control steps. Repeat targets as needed."""


def schema(n, cap):
    result = generation_schema(cap)
    row = result["properties"]["points"]["items"]
    row["minItems"] = row["maxItems"] = n * 8
    return result


def validate(points, n, cap):
    rows = np.asarray(points)
    if rows.dtype.kind not in "iuf" or rows.ndim != 2 or rows.shape[1] != n * 8 or not 1 <= len(rows) <= cap:
        raise ValueError("Wrong joint waypoint shape or type")
    rows = rows.astype(float).reshape(-1, n, 8)
    q = rows[:, :, 3:7]
    norms = np.linalg.norm(q, axis=2, keepdims=True)
    if not np.isfinite(rows).all() or (abs(norms - 1) > .03).any() or (abs(rows[:, :, 7]) > 1).any():
        raise ValueError("Invalid TCP, quaternion or gripper")
    q /= norms
    return rows
