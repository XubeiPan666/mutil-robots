"""Static RoboFactory task descriptions for the optional-R1 policy only."""

from .adaptive import SKILLS
from .tasks import TASKS
from .tool_schema import task_text


_CAMERA_HEIGHT = (
    "The camera body and meat must BOTH be more than 20 cm above panda-0's base plane "
    "at the same time. Estimate object heights from the views and observed motion. "
    "Gripper height alone cannot establish either object's height."
)
_CAMERA_RECOVERY = (
    "Check for slipping on both supports. If camera height is uncertain, lift both sides "
    "together while keeping it level. Once high, keep it steady and make small controlled "
    "adjustments of the meat in height, depth or lateral position, one axis at a time."
)
_SHOE_RECOVERY = (
    "If the shoe slips, approach a visible edge from a new angle. Stage within reach "
    "of the next arm and clear its grasp path before it closes."
)
_STACK_RECOVERY = (
    "Check the base first. If a layer shifted, clear the approach and recenter it "
    "before adding the next. Keep the waiting grippers out of the vertical path."
)

# Extra success details, arm assignments, recovery. Reuse the demonstrated techniques
# and the public goal without changing prompts for other controllers.
_DETAILS = {
    "PickMeat": (
        "Lift the meat more than 15 cm above the robot base plane.",
        "Panda-0 pinches and lifts.",
        "If the meat stays down, change pinch angle or depth and check a short test lift.",
    ),
    "StackCube": (
        "Center blue directly on the upper face of pink.",
        "Panda-0 carries blue and releases it onto pink.",
        "If the base moved, realign to its observed center before lowering again.",
    ),
    "StrikeCube": (
        "Bring the hammer's striking point within 2.5 cm in 3D of the cube's top center.",
        "Panda-0 holds the handle and strikes with the head.",
        "If off center, check the head-to-grip offset and wrist rotation before another stroke.",
    ),
    "LiftBarrier": (
        "Raise the barrier more than 15 cm above the robot base plane.",
        "Panda-0 and panda-1 each support one end.",
        "If it tips, stabilize the supported end and restore the other grip before lifting together.",
    ),
    "PassShoe": (
        "Finish within 10 cm horizontally of the goal center.",
        "Panda-0 passes to panda-1, who delivers.",
        _SHOE_RECOVERY,
    ),
    "PlaceFood": (
        "The meat must be inside the pot, within 10 cm horizontally of its center "
        "and below 10 cm above the base plane.",
        "Panda-1 holds the lid clear while panda-0 deposits the meat.",
        "If the lid blocks entry, shift it aside while holding it. Recenter over the opening.",
    ),
    "TwoRobotsStackCube": (
        "Keep the stack centered on the mark with both cubes released.",
        "Panda-0 places blue, then panda-1 places green.",
        _STACK_RECOVERY,
    ),
    "ThreeRobotsStackCube": (
        "Keep all three layers centered and release every cube.",
        "Panda-0 places blue, panda-1 green, panda-2 red.",
        _STACK_RECOVERY,
    ),
    "CameraAlignment": (
        _CAMERA_HEIGHT,
        "Panda-0 and panda-1 jointly support the camera. Panda-2 presents the meat.",
        _CAMERA_RECOVERY,
    ),
    "TakePhoto": (
        _CAMERA_HEIGHT + " Maintain both heights and alignment through shutter operation.",
        "Panda-0 and panda-1 continuously support the camera. Panda-2 holds the meat "
        "facing the lens. Panda-3 operates the shutter only once both objects are high.",
        "After unsuccessful shutter attempts, recheck BOTH heights and support before "
        "pressing again. " + _CAMERA_RECOVERY + " Realign panda-3 to the moved camera.",
    ),
    "LongPipelineDelivery": (
        "Finish within 10 cm horizontally of the goal center.",
        "Relay from panda-3 to panda-2 to panda-1. Panda-0 receives and delivers.",
        _SHOE_RECOVERY,
    ),
}


def task_guidance(task):
    details, roles, recovery = _DETAILS[task]
    return task_text(f"{TASKS[task][1]} {details}", roles, SKILLS[task], recovery)
