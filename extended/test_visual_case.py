import json
import unittest
from pathlib import Path

import numpy as np

from extended.visual_case import TASK, TASK_BLOCK, VARIANTS, prepare, transform


class Scene:
    def __init__(self):
        self.bowls = {name: [x, 0., .8] for name, x in (("b", .2), ("c", .0), ("a", -.2))}
        self.left = [-.2, -.15, .8]
        self.jaws = [.04, -.04]

    def state(self):
        return {}

    def objects(self, errors):
        return [dict(category="bowl", name=name, inst="actor_"+name, model_id=n, centroid_m=pos)
                for n, (name, pos) in enumerate(self.bowls.items())]

    def robot(self, _):
        return {arm: dict(grasp_center_m=self.left if arm == "left" else [.15, -.15, .85],
                          gripper_position_m=self.jaws) for arm in ("left", "right")}


class VisualCaseTests(unittest.TestCase):
    def test_prompt_bound_to_frozen_benchmark(self):
        lines = TASK_BLOCK.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("Global Task: "))
        self.assertTrue(lines[1].startswith("Sub Task: "))
        self.assertTrue(lines[2].startswith("Atom Task: left arm: "))

    def test_camera_transform_preserves_control_and_affects_every_view(self):
        inputs = {c: np.full((3, 5, 3), 120, np.uint8) for c in ("head", "left_wrist", "right_wrist")}
        for condition in VARIANTS:
            output = transform(inputs, condition)
            for name, image in output.items():
                self.assertEqual(image.shape, inputs[name].shape)
                self.assertEqual(image.dtype, np.uint8)
                self.assertTrue(np.all(inputs[name] == 120))
                r, g, b = (int(x) for x in image[0, 0])
                if condition == "control":
                    self.assertTrue(np.array_equal(image, inputs[name]))
                elif condition == "exposure_low":
                    self.assertEqual((r, g, b), (86, 86, 86))
                else:
                    self.assertGreater(r, g)
                    self.assertEqual(g, 120)
                    self.assertLess(b, g)
        with self.assertRaises(ValueError):
            transform({"eye": inputs["head"].astype(float)}, "control")

    def test_no_credit_for_moved_bowl_or_closed_jaw(self):
        s = Scene()
        case = prepare(s, s, 2, "warm_white_balance", None)
        self.assertEqual(case.target, "a")
        self.assertEqual(len(case.observe(0)["pair_pose"]), 15)
        s.bowls["a"][1] = -.04
        self.assertAlmostEqual(case.observe(1)["progress_mm"], 0)
        s.left[1] += .04
        self.assertFalse(case.observe(2)["goal"])
        s.bowls["a"][1] = 0.
        self.assertTrue(case.observe(3)["goal"])
        s.jaws[:] = [.02, -.02]
        self.assertFalse(case.observe(4)["goal"])

    def test_early_success_does_not_end_rollout_and_requires_last_eight(self):
        for gap, expected in ((56, True), (57, False)):
            s = Scene()
            case = prepare(s, s, 0, "control", None)
            self.assertFalse(case.advance(case.observe(0)))
            for step in range(1, 65):
                s.left[1] = -.15 if step == gap else -.10
                changed = case.advance(case.observe(step))
                self.assertEqual(changed, step == 64 and expected)
            self.assertEqual(case.done, expected)

    def test_reject_ambiguous_target_and_step_gaps(self):
        s = Scene()
        s.bowls["c"][0] = -.195
        with self.assertRaisesRegex(ValueError, "uniquely"):
            prepare(s, s, 3, "control", None)
        s = Scene()
        case = prepare(s, s, 3, "control", None)
        case.advance(case.observe(1))
        with self.assertRaisesRegex(ValueError, "nonconsecutive"):
            case.advance(case.observe(3))


if __name__ == "__main__":
    unittest.main()
