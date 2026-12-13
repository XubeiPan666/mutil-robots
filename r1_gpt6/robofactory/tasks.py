"""Public task goals only. No demonstration phases or scene state."""
TASKS = {
    "PickMeat": (1, "Pick up and lift the meat."),
    "StackCube": (1, "Stack the blue cube on the pink cube."),
    "StrikeCube": (1, "Use the hammer to strike the top of the cube."),
    "LiftBarrier": (2, "Lift the barrier together."),
    "PassShoe": (2, "Pass the shoe and deliver it to the marked goal."),
    "PlaceFood": (2, "Place the meat into the pot."),
    "TwoRobotsStackCube": (2, "Stack blue below green on the marked goal and release."),
    "CameraAlignment": (3, "Raise the camera and the meat together and align the camera to photograph the meat."),
    "ThreeRobotsStackCube": (3, "Build a stack on the marked goal, blue bottom, green middle, red top. Release it."),
    "LongPipelineDelivery": (4, "Pass the shoe along the line to the marked goal."),
    "TakePhoto": (4, "Hold up the meat and camera, pose the meat for the camera and press the shutter."),
}
