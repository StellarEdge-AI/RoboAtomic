import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from extended.transfer_case import HORIZON, Transfer, _aabb, states


class HandoffChecks(unittest.TestCase):
    def setUp(self):
        self.raw = dict(donor_contacts=[1, 1, 0], receiver_contacts=[0, 0, 0],
                        bottom_clearance_m=.04, other_aabb_gap_m=.05, donor_aperture_m=.05,
                        receiver_aperture_m=.08, receiver_end_distance_m=.20,
                        target_in_receiver_m=[0., 0., .03], target_in_receiver_xyzw=[0., 0., 0., 1.])
        self.case = Transfer("left", lambda step: dict(step=step, **self.raw))
        self.step = 0

    def move(self, count, **update):
        self.raw.update(update)
        for _ in range(count):
            self.step += 1
            self.case.advance(self.case.observe(self.step))

    def shared(self):
        self.move(2, receiver_end_distance_m=.01)
        self.assertEqual(self.case.stage, 1)
        self.move(3, receiver_contacts=[2, 1, 0], receiver_aperture_m=.052)
        self.assertEqual(self.case.first_shared_step, 5)

    def released(self):
        self.move(8, donor_contacts=[0, 0, 0], donor_aperture_m=.088)

    def test_true_transfer_requires_terminal_receiver_only_stability(self):
        self.shared()
        self.released()
        self.assertEqual(self.case.first_transfer_step, 13)
        self.assertFalse(self.case.done)
        self.move(HORIZON - self.step)
        self.assertTrue(self.case.done)
        self.assertEqual(self.case.stage, 3)

    def test_touch_on_one_finger_does_not_certify_receiver_grasp(self):
        self.move(HORIZON, receiver_contacts=[2, 0, 0], receiver_end_distance_m=.01)
        self.assertIsNone(self.case.first_shared_step)
        self.assertFalse(self.case.done)

    def test_placing_and_regrasping_does_not_count_as_handoff(self):
        self.shared()
        self.move(1, donor_contacts=[1, 1, 1], receiver_contacts=[2, 1, 1])
        self.move(HORIZON - self.step, donor_contacts=[0, 0, 0], receiver_contacts=[2, 1, 0],
                  donor_aperture_m=.088)
        self.assertEqual(self.case.first_lost_hold_step, 6)
        self.assertIsNone(self.case.first_transfer_step)
        self.assertFalse(self.case.done)

    def test_loss_after_successful_exchange(self):
        self.shared()
        self.released()
        self.move(HORIZON - 1 - self.step)
        self.move(1, receiver_contacts=[0, 0, 0])
        self.assertEqual(self.case.first_transfer_step, 13)
        self.assertFalse(self.case.done)

    def test_unsupported_end_condition_and_slip(self):
        self.shared()
        self.released()
        self.move(HORIZON - 2 - self.step, other_aabb_gap_m=0.)
        self.move(2, other_aabb_gap_m=.10)
        self.assertFalse(self.case.done)
        q = Transfer("right", lambda step: dict(step=step, **self.raw))
        self.assertIn("from the right gripper to the left gripper", q.prompt())
        self.assertIn("right arm: Carry the held block", q.prompt())
        self.setUp()
        self.shared()
        self.released()
        self.move(HORIZON - 1 - self.step)
        self.move(1, target_in_receiver_m=[.015, 0., .03])
        self.assertFalse(self.case.done)

    def test_geometry_and_missing_sensor_consistency(self):
        lo, hi = _aabb([0, 0, .8], Rotation.from_euler("z", 90, degrees=True),
                       [-.05, -.025, -.007], [.05, .025, .007])
        np.testing.assert_allclose(lo, [-.025, -.05, .793])
        np.testing.assert_allclose(hi, [.025, .05, .807])
        with self.assertRaises(ValueError):
            states(dict(self.raw, receiver_contacts=[1, 1, 1]))


if __name__ == "__main__":
    unittest.main()
