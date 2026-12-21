from collections import Counter, defaultdict
from copy import deepcopy
import unittest

import numpy as np

from extended import expansion_visual as visual


class Scene:
    def __init__(self):
        self.positions = [[-.2, .0, .8], [.05, .0, .8], [.22, .1, .8]]
        self.hand = [-.2, -.20, .90]
        self.jaws = [.04, -.04]

    def state(self):
        return {}

    def objects(self, _errors):
        return [dict(type="rigid", name=f"mug{i}", category="mug", model_id=22, inst=f"rigid_{i}",
                     centroid_m=list(p), top_z_m=p[2] + .04) for i, p in enumerate(self.positions)]

    def robot(self, _state):
        return {side: dict(grasp_center_m=self.hand if side == "left" else [.25, -.2, .9],
                           gripper_position_m=list(self.jaws)) for side in ("left", "right")}


class ExpansionVisualTests(unittest.TestCase):
    def test_exact_distinct_cases_have_same_layout_control(self):
        self.assertEqual(len(visual.CASES), 26)
        self.assertEqual(len({(c["task"], c["layout"], c["variant"]) for c in visual.CASES}), 26)
        self.assertEqual(len({c["id"] for c in visual.CASES}), 26)
        self.assertTrue(all(c["id"].isascii() and "--" not in c["id"] for c in visual.CASES))
        groups = defaultdict(set)
        for case in visual.CASES:
            groups[case["group"]].add(case["variant"])
        self.assertEqual(Counter(len(v) for v in groups.values()), {2: 4, 3: 6})
        self.assertTrue(all({"control", "grayscale"} <= vs for vs in groups.values()))

    def test_interventions_on_every_rgb_view(self):
        rng = np.random.default_rng(7)
        inputs = {k: rng.integers(0, 256, size=(13, 17, 3), dtype=np.uint8) for k in ("head", "l", "r")}
        originals = deepcopy(inputs)
        gray = visual.transform(inputs, "grayscale")
        low = visual.transform(inputs, "low_resolution")
        ctrl = visual.transform(inputs, "control")
        for name, source in inputs.items():
            np.testing.assert_array_equal(source, originals[name])
            np.testing.assert_array_equal(source, ctrl[name])
            for used in (gray[name], low[name]):
                self.assertEqual(used.shape, source.shape)
                self.assertEqual(used.dtype, source.dtype)
                self.assertFalse(np.array_equal(source, used))
            self.assertTrue(np.all(gray[name][:, :, 0] == gray[name][:, :, 1]))
            self.assertTrue(np.all(gray[name][:, :, 2] == gray[name][:, :, 1]))
            self.assertLess(low[name].std(), source.std() / 2)

    def run_case(self, alter=None):
        scene = Scene()
        spec = visual.CASES[0]
        obs = visual.prepare(scene, scene, spec, None)
        self.assertEqual(len(obs.prompt().splitlines()), 3)
        frames = [obs.observe(0)]
        self.assertEqual(frames[0]["target_id"], ["mug0", "mug", "22"])
        for step in range(1, 65):
            scene.hand = [-.2, -.004, .88]
            if alter:
                alter(step, scene)
            frames.append(obs.observe(step))
            obs.advance(frames[-1])
        record = dict(frames=frames, completed=obs.stage, success=obs.done)
        self.assertEqual(visual.verify(spec, record)["success"], obs.done)
        return record

    def test_pass_and_independent_recomputation(self):
        record = self.run_case()
        self.assertTrue(record["success"])
        record["frames"][-2]["pair_pose"][1] -= .13
        with self.assertRaisesRegex(ValueError, "disagrees"):
            visual.verify(visual.CASES[0], record)

    def test_require_full_settled_open_window_and_stationary_scene(self):
        def wrist(step, scene):
            if step == 60:
                scene.hand[1] = -.023 # both positions are in tolerance, yet insufficiently settled

        def closed(step, scene):
            if step == 60:
                scene.jaws = [.02, -.02]

        def bump(step, scene):
            if step == 60:
                scene.positions[2][1] += .03

        for perturb in (wrist, closed, bump):
            self.assertFalse(self.run_case(perturb)["success"])

    def test_target_identity_and_rank_must_be_unambiguous(self):
        record = self.run_case()
        record["frames"][-1]["target_instance"] = "different"
        with self.assertRaisesRegex(ValueError, "instance"):
            visual.verify(visual.CASES[0], record)
        scene = Scene()
        scene.positions[1][0] = scene.positions[0][0] + .002
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            visual.prepare(scene, scene, visual.CASES[0], None)


if __name__ == "__main__":
    unittest.main()
