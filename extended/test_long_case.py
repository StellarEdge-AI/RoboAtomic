import unittest

from extended.long_case import LongCase, STAGES


def sample(step):
    return dict(step=step, x_mm=0., y_mm=0., z_mm=35., tilt_deg=0., yaw_error_deg=0.,
                region=True, held=True, detached=False, supported=False, jaw_m=.021,
                target_world_m=[0., 0., .80], target_quaternion_xyzw=[0., 0., 0., 1.],
                tcp_world_m=[0., 0., .81], tcp_above_block_top_mm=0.)


class StageTests(unittest.TestCase):
    def setUp(self):
        self.fields = {}
        self.case = LongCase("left", lambda n: {**sample(n), **self.fields})
        self.n = 0

    def steps(self, count, **fields):
        self.fields.update(fields)
        for _ in range(count):
            self.n += 1
            self.case.advance(self.case.observe(self.n))

    def test_left_and_right_prompt(self):
        for arm in ("left", "right"):
            case = LongCase(arm, sample)
            for stage in range(len(STAGES)):
                case.stage = stage
                g, s, a = case.prompt().splitlines()
                self.assertTrue(g.startswith("Global Task: Place the rectangular block"))
                self.assertTrue(s.startswith("Sub Task: "))
                self.assertIn("Left arm: ", a)
                self.assertIn("; right arm: ", a)
                self.assertIn("right arm: Keep still." if arm == "left" else "Left arm: Keep still;", a)

    def test_end_to_end_and_wrong_contact(self):
        self.steps(5, held=False)
        self.steps(2, held=True)
        self.steps(1, supported=True)
        self.steps(2, supported=False)
        self.assertEqual(self.case.stage, 0)
        self.steps(1)
        self.assertEqual(self.case.stage, 1)
        self.steps(5, z_mm=7., region=False)
        self.assertEqual(self.case.stage, 1)
        self.steps(3, region=True)
        self.assertEqual(self.case.stage, 2)
        self.steps(5, held=False, detached=True, jaw_m=.068)
        self.assertEqual(self.case.stage, 2)
        self.steps(3, supported=True)
        self.assertEqual(self.case.stage, 3)
        self.steps(12)
        self.assertFalse(self.case.done)
        self.steps(7, tcp_world_m=[0., 0., .86], tcp_above_block_top_mm=40.)
        self.steps(1, target_world_m=[.022, 0., .80])
        self.assertFalse(self.case.done)
        self.steps(7)
        self.assertTrue(self.case.done)

    def test_one_native_step_per_observation(self):
        self.assertFalse(self.case.advance(self.case.observe(0)))
        with self.assertRaises(ValueError):
            self.case.advance(self.case.observe(2))


if __name__ == "__main__":
    unittest.main()
