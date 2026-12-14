"""Optional hand-mounted RGB sensors for the original Panda articulations."""
from contextlib import contextmanager
from copy import copy
import math


WRIST_PROMPT = """
Each wrist_camera_agentN is attached to panda-N's hand and looks between its fingers.
It moves with that hand. Use the fixed views for global alignment and wrist views for contact."""


def camera_names(n, wrist):
    names = {"head_camera"} if n == 1 else {"head_camera_global", *(f"head_camera_agent{i}" for i in range(n))}
    if wrist:
        names.update(f"wrist_camera_agent{i}" for i in range(n))
    return names


def wrist_configs(agent, size):
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils.sapien_utils import look_at

    # The Panda fingers open along hand Y, and the TCP is along hand Z.
    return [
        CameraConfig(
            uid=f"wrist_camera_agent{i}",
            pose=look_at([0.055, 0, 0.035], [0, 0, 0.125], up=[-1, 0, 0]),
            mount=arm.robot.links_map["panda_hand"],
            fov=math.pi / 2, near=0.01, far=10, **size,
        )
        for i, arm in enumerate(getattr(agent, "agents", [agent]))
    ]


@contextmanager
def sensor_variant(env_id, size, enabled):
    """Scope registration to gym.make inside the single-episode worker."""
    if not enabled:
        yield
        return
    from mani_skill.utils.registration import REGISTERED_ENVS

    original = REGISTERED_ENVS[env_id]

    class WithWrist(original.cls):
        @property
        def _default_sensor_configs(self):
            return [*super()._default_sensor_configs, *wrist_configs(self.agent, size)]

    variant = copy(original)
    variant.cls = WithWrist
    REGISTERED_ENVS[env_id] = variant
    try:
        yield
    finally:
        REGISTERED_ENVS[env_id] = original
