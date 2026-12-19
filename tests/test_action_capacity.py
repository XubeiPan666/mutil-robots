import json
import numpy as np
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from r1_gpt6.action_capacity import GenerationController
from r1_gpt6.controller import CAMERAS


class FakeArm:
    def __init__(self, planner, agent):
        self.q = np.zeros(9)
        self.measured = np.eye(4)

    def preview(self, rows):
        return rows.tolist()

    def bounded_step(self, target, measured):
        return np.full(7, target["position"][0])


class FakeReviewer:
    def review_content(self, content, schema):
        req = json.loads(content[0]["text"])
        n = req["generate_points"]
        assert schema["properties"]["points"]["maxItems"] == n
        row = [0.2, 0, 0, 1, 0, 0, 0, -1] * 2
        return {"points": [row] * n}


class TestActionCapacity(unittest.TestCase):
    def test_generation_visibility_and_execution(self):
        for stage, prefixes in (("initial10", [10, 0]), ("generate", [0, 0]), ("continue10", [10, 10])):
            with self.subTest(stage=stage), TemporaryDirectory() as tmp:
                check_rounds(Path(tmp), stage, prefixes)


def check_rounds(tmp_path, stage, prefixes):
    controller = GenerationController(stage, FakeReviewer(), tmp_path, 5, "indomain", 1002, arm_factory=FakeArm)
    planner = SimpleNamespace(planner=[None,None],env_agent=[None,None])
    example = {k:np.zeros((4,4,3),np.uint8) for k in CAMERAS}
    example.update(task="pick | wait",gripper_position_agent0=1,gripper_position_agent1=1)
    raw = np.full((50,16),0.75)
    for turn, prefix in enumerate(prefixes):
        assert controller.needs_r1() == bool(prefix)
        selected = controller.select(planner,example,raw if prefix else None,1,{1:"pick"},4000,
                                     sim_step=50*turn,max_sim_steps=4000,control_freq=20)
        folder = tmp_path/f"decision_{turn:04d}"
        req = json.loads((folder/"request.json").read_text())
        assert ("prefix" in req) == bool(prefix)
        if prefix:
            assert len(req["prefix"]["left"]) == len(req["prefix"]["right"]) == 10
        for i in range(50):
            controller.resolve_waypoint(i, [np.zeros(7)]*2)
        np.testing.assert_array_equal(raw[:prefix],selected[:prefix])
        assert (selected[prefix:,:7] == 0.2).all()
        assert (selected[prefix:,7] == -1).all()
