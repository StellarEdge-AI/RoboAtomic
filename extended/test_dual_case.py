import json
import unittest

import numpy as np

from extended.dual_case import HORIZON, SIDES, VARIANTS, prepare
from spatial.native import MARKERS


class Rig:
    def __init__(self):
        self.centers = dict(left=np.array([-.30, -.20, .92]), right=np.array([.30, -.20, .92]))
        self.jaws = dict(left=.08, right=.08)

    def state(self):
        return {"arms": {s: dict(ee_pose=dict(position_m=self.centers[s] - [.1501, 0., 0.],
                                              quaternion_xyzw=[0., 0., 0., 1.]),
                                 gripper=dict(position_m=[self.jaws[s] / 2, -self.jaws[s] / 2]))
                         for s in SIDES}}


class Scene:
    def table(self, errors):
        return dict(top_z_m=.765)

    def objects(self, errors):
        return [dict(inst="block", bbox_local_min_m=[-.03] * 3, bbox_local_max_m=[.03] * 3,
                     position_m=[.20, .20, .795], quaternion_xyzw=[0., 0., 0., 1.])]


class RendezvousTests(unittest.TestCase):
    def setUp(self):
        MARKERS.clear()
        self.addCleanup(MARKERS.clear)
        self.rig = Rig()
        self.case = prepare(self.rig, Scene(), 0, VARIANTS[0], None)

    def step(self, i):
        f = self.case.observe(i)
        json.dumps(f, allow_nan=False)
        self.case.advance(f)
        return f

    def test_mirrored_roles_share_marker_and_both_have_to_move(self):
        start = self.case.observe(0)
        self.assertFalse(start["both_at_target"])
        self.assertEqual(len(start["pair_pose"]), 12)
        for layout in range(8):
            left, right = [prepare(self.rig, Scene(), layout, v, None) for v in VARIANTS]
            np.testing.assert_array_equal(left.goals["left"], right.goals["right"])
            self.assertAlmostEqual(left.offset[0], -right.offset[0])
            self.assertEqual(len(left.prompt().splitlines()), 3)
            self.assertIn("right arm: Move", left.prompt())
            self.assertNotEqual(left.prompt(), right.prompt())
            self.assertGreater(min(left.initial_distance.values()), .085)
        self.rig.centers[self.case.receiver] = self.case.goals[self.case.receiver]
        f = self.step(1)
        self.assertTrue(f["receiver_at_target"])
        self.assertFalse(f["relative_aligned"])
        self.assertFalse(f["both_at_target"])
        self.assertAlmostEqual(f["right_progress_mm"], 0.)

    def test_joint_arrival_needs_absolute_target_and_both_open(self):
        self.rig.centers = {s: self.case.goals[s] + [0., .05, 0.] for s in SIDES}
        f = self.step(1)
        self.assertTrue(f["relative_aligned"])
        self.assertFalse(f["receiver_at_target"])
        self.rig.centers = self.case.goals.copy()
        self.rig.jaws["left"] = .03
        self.assertFalse(self.step(2)["both_at_target"])

    def test_early_success_does_not_mask_terminal_slip(self):
        self.rig.centers = self.case.goals.copy()
        for i in range(1, HORIZON):
            f = self.step(i)
            self.assertEqual(f["settled_window"], i >= 8)
            self.assertFalse(self.case.done)
        self.rig.centers["right"] = self.case.goals["right"] + [.04, 0., 0.]
        f = self.step(HORIZON)
        self.assertEqual(f["first_joint_window_step"], 8)
        self.assertFalse(self.case.done)

    def test_terminal_stop_requires_small_motion_within_the_goal(self):
        for i in range(1, HORIZON - 7):
            self.rig.centers = {s: self.case.goals[s] + [0., (-1) ** i * .009, 0.] for s in SIDES}
            f = self.step(i)
            self.assertTrue(f["both_at_target"])
            self.assertFalse(f["settled_window"])
        self.rig.centers = self.case.goals.copy()
        for i in range(HORIZON - 7, HORIZON + 1):
            self.step(i)
        self.assertTrue(self.case.done)


if __name__ == "__main__":
    unittest.main()
