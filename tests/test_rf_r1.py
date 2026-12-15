import unittest
from pathlib import Path

import numpy as np

from r1_gpt6.robofactory.phases import ACGController, Controller, PLAN, GATES, TASKS
from r1_gpt6.robofactory.serve_r1 import predict


class PhaseTests(unittest.TestCase):
    def test_prompts(self):
        table = Path("scripts/robofactory/阶段与逐臂指令.md").read_text(encoding="utf8")
        self.assertEqual(TASKS.keys(), PLAN.keys())
        self.assertEqual(TASKS.keys(), GATES.keys())
        for task, (n, _) in TASKS.items():
            Controller(task, np.zeros((n, 8)))
            rows = table.split("## " + task + "\n")[1].split("## ")[0].splitlines()
            prompts = [[s.strip() for s in row.split("|")[3:-1]] for row in rows if "| [" in row]
            self.assertEqual(prompts, [p["prompts"] for p in PLAN[task]])
            self.assertTrue(all(len(row) == n for row in prompts))

    def test_all_arms_must_close_and_move(self):
        state = np.zeros((2, 8))
        ctl = Controller("TwoRobotsStackCube", state)
        state[:, 7] = [.035, 0]
        for _ in range(100):
            self.assertIsNone(ctl.update(state, -np.ones(2)))
        state[1, 7] = .035
        self.assertIsNone(ctl.update(state, -np.ones(2)))
        self.assertEqual(ctl.update(state, -np.ones(2)), "grip")
        state[0, 0] = .5
        for _ in range(100):
            self.assertIsNone(ctl.update(state, -np.ones(2)))
        state[1, 0] = .5
        self.assertEqual(ctl.update(state, -np.ones(2)), "move")

    def test_order_and_camera_mask(self):
        class Fake:
            def infer(self, example, noise):
                self.views.append((example["prompt"], example["image"]["left_wrist_0_rgb"][0, 0, 0],
                                   example["image_mask"]["left_wrist_0_rgb"]))
                return dict(actions=np.full((50, 8), example["state"][0]))
        policy = Fake()
        for n in range(1, 5):
            policy.views = []
            images = np.zeros((1 if n == 1 else n+1, 240, 320, 3), np.uint8)
            for i in range(len(images)):
                images[i].fill(i)
            actions = predict(policy, np.arange(n*8).reshape(n, 8), images, list(range(n)), 1000, 0)
            self.assertEqual(policy.views, [(str(i), i+1 if n > 1 else 0, n > 1) for i in range(n)])
            self.assertEqual(actions[0, :, 0].tolist(), list(range(0, n*8, 8)))


class ACGPhaseTests(unittest.TestCase):
    def test_empty_closure_is_an_event_not_a_grasp_label(self):
        state = np.zeros((1, 8))
        state[:, 7] = .08
        ctl = ACGController("PickMeat", state)
        for _ in range(3):
            self.assertIsNone(ctl.update(state, -np.ones(1)))
        state[:, 7] = 0
        self.assertIsNone(ctl.update(state, -np.ones(1)))
        self.assertEqual(ctl.update(state, -np.ones(1)), "closed")
        self.assertEqual(ctl.phase["prompts"], ["Lift the meat."])

    def test_early_closure_during_camera_move(self):
        state = np.zeros((3, 8))
        state[:, 7] = .08
        ctl = ACGController("CameraAlignment", state)
        state[2, 7] = .03
        cmd = np.array([1., 1., -1.])
        for _ in range(100):
            self.assertIsNone(ctl.update(state, cmd))
        state[:2, 0] = .5
        self.assertEqual(ctl.update(state, cmd), "motion_duration")
        self.assertIsNone(ctl.update(state, cmd))
        self.assertEqual(ctl.update(state, cmd), "closed")

    def test_reopen_cancels_before_peer_closes(self):
        state = np.zeros((2, 8))
        state[:, 7] = .08
        ctl = ACGController("TwoRobotsStackCube", state)
        for widths in ([.04, .08], [.08, .04]):
            state[:, 7] = widths
            for _ in range(3):
                self.assertIsNone(ctl.update(state, -np.ones(2)))
        state[:, 7] = .04
        self.assertIsNone(ctl.update(state, -np.ones(2)))
        self.assertEqual(ctl.update(state, -np.ones(2)), "closed")

    def test_shoe_release_requires_motion_and_open_command(self):
        state = np.zeros((2, 8))
        state[:, 7] = .08
        ctl = ACGController("PassShoe", state)
        state[0, 7] = .054
        for _ in range(2):
            ctl.update(state, np.array([-1., 1.]))
        self.assertEqual(ctl.index, 1)
        for _ in range(3):
            self.assertIsNone(ctl.update(state, np.ones(2)))
        state[0, 7] = .063
        self.assertIsNone(ctl.update(state, np.ones(2)))
        self.assertEqual(ctl.update(state, np.ones(2)), "opened")
