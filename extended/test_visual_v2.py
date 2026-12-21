"""Unit tests for RoboAtomic Track IV Visual Robustness (Stages 1-4)."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from extended import visual_v2, visual_v2_batch


class TestVisualV2CatalogAndTransforms(unittest.TestCase):
    def test_catalog_structure(self):
        cases = visual_v2.CASES
        # 3 base tasks x 4 layouts x 8 default variants = 96 cases
        self.assertEqual(len(cases), 3 * 4 * len(visual_v2.DEFAULT_VARIANTS))
        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        tasks = {c["base_task"] for c in cases}
        self.assertEqual(tasks, {"put_bottles_into_dustbin", "arrange_largest_number", "bowl_pickup"})
        stages = {c["perturbation_stage"] for c in cases}
        self.assertEqual(stages, {"control", "photometric", "table_texture", "distractors", "camera_jitter"})

    def test_2d_photometric_transforms(self):
        rng = np.random.default_rng(7)
        rgb = rng.integers(60, 210, size=(48, 64, 3), dtype=np.uint8)
        imgs = {"cam_head": rgb, "cam_left_wrist": rgb.copy(), "cam_right_wrist": rgb.copy()}

        ctrl = visual_v2.transform(imgs, "control")
        np.testing.assert_array_equal(ctrl["cam_head"], rgb)

        low = visual_v2.transform(imgs, "exposure_low")
        self.assertLess(low["cam_head"].mean(), rgb.mean() - 25.0)

        warm = visual_v2.transform(imgs, "warm_white_balance")
        self.assertGreater(warm["cam_head"][:, :, 0].mean(), warm["cam_head"][:, :, 2].mean() + 10.0)

        gray = visual_v2.transform(imgs, "grayscale")
        np.testing.assert_array_equal(gray["cam_head"][:, :, 0], gray["cam_head"][:, :, 1])
        np.testing.assert_array_equal(gray["cam_head"][:, :, 1], gray["cam_head"][:, :, 2])

        # Hardened v2.1 photometric variants
        dark = visual_v2.transform(imgs, "exposure_dark")
        self.assertLess(dark["cam_head"].mean(), low["cam_head"].mean() - 10.0)
        self.assertGreater(dark["cam_head"].mean(), 20.0)  # dim but never pure black
        # Deterministic sensor noise across repeated calls
        dark2 = visual_v2.transform(imgs, "exposure_dark")
        np.testing.assert_array_equal(dark["cam_head"], dark2["cam_head"])

        over = visual_v2.transform(imgs, "exposure_overexposed")
        self.assertGreater(over["cam_head"].mean(), rgb.mean() + 35.0)

        cool = visual_v2.transform(imgs, "color_shift_cool")
        self.assertGreater(cool["cam_head"][:, :, 2].mean(), cool["cam_head"][:, :, 0].mean() + 35.0)

        # 3D variants pass through RGB unchanged in 2D stage
        pass_3d = visual_v2.transform(imgs, "table_dark_slate")
        np.testing.assert_array_equal(pass_3d["cam_head"], rgb)

        with self.assertRaises(ValueError):
            visual_v2.transform(imgs, "nonexistent_variant")


class TestVisualV2Stage2Textures(unittest.TestCase):
    def test_procedural_textures(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_chk = visual_v2.generate_procedural_texture_png("table_checker_cloth", Path(tmp) / "checker.png", size=128)
            with Image.open(p_chk) as im_chk:
                arr_chk = np.asarray(im_chk)
            self.assertEqual(arr_chk.shape, (128, 128, 3))
            # High contrast between bright beige and dark blue squares
            self.assertGreater(float(arr_chk.std()), 45.0)

            p_lin = visual_v2.generate_procedural_texture_png("table_linen_blue", Path(tmp) / "linen.png", size=128)
            with Image.open(p_lin) as im_lin:
                arr_lin = np.asarray(im_lin)
            self.assertEqual(arr_lin.shape, (128, 128, 3))
            # Blue channel dominates
            self.assertGreater(arr_lin[:, :, 2].mean(), arr_lin[:, :, 0].mean() + 40.0)

            p_plaid = visual_v2.generate_procedural_texture_png("table_busy_plaid", Path(tmp) / "plaid.png", size=256)
            with Image.open(p_plaid) as im_plaid:
                arr_plaid = np.asarray(im_plaid)
            self.assertEqual(arr_plaid.shape, (256, 256, 3))
            self.assertGreater(float(arr_plaid.std()), 40.0)


class TestVisualV2Stage3Distractors(unittest.TestCase):
    def test_planner_enforces_clearances_and_determinism(self):
        objs = [
            {"centroid_m": [-0.15, 0.02, 0.78], "bbox_local_min_m": [-0.03, -0.03, -0.05], "bbox_local_max_m": [0.03, 0.03, 0.05]},
            {"centroid_m": [0.16, 0.02, 0.78], "bbox_local_min_m": [-0.06, -0.06, -0.08], "bbox_local_max_m": [0.06, 0.06, 0.08]},
        ]
        hands = [(-0.22, -0.18), (0.22, -0.18)]
        corridor = ((-0.15, 0.02), (0.16, 0.02))
        kwargs = dict(
            table_bounds_xy=((-0.48, 0.48), (-0.30, 0.30)),
            table_top_z=0.75,
            existing_objects=objs,
            hand_positions_xy=hands,
            corridor_xy=corridor,
            count=3,
            seed_key="put_bottles_into_dustbin--0--distractors_clutter",
        )
        p1 = visual_v2.plan_distractor_placements(**kwargs)
        p2 = visual_v2.plan_distractor_placements(**kwargs)
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 3)

        for i, a in enumerate(p1):
            pt = np.array([a["x"], a["y"]])
            self.assertTrue(-0.40 <= a["x"] <= 0.40)
            self.assertTrue(-0.22 <= a["y"] <= 0.22)
            for o in objs:
                self.assertGreaterEqual(np.linalg.norm(pt - np.array(o["centroid_m"][:2])), 0.12)
            for h in hands:
                self.assertGreaterEqual(np.linalg.norm(pt - np.array(h)), 0.10)
            self.assertGreaterEqual(
                visual_v2._point_to_segment_dist_2d(pt, np.array(corridor[0]), np.array(corridor[1])),
                0.09,
            )
            for j in range(i + 1, len(p1)):
                b = p1[j]
                self.assertGreaterEqual(math.hypot(a["x"] - b["x"], a["y"] - b["y"]), 0.12)

        # Also test dense near-ring placement (6 props, 3 in near_ring)
        dense = visual_v2.plan_distractor_placements(
            table_bounds_xy=((-0.44, 0.44), (-0.28, 0.28)),
            table_top_z=0.75,
            existing_objects=objs,
            hand_positions_xy=hands,
            corridor_xy=corridor,
            count=6,
            near_ring_count=3,
            near_ring_min_m=0.085,
            near_ring_max_m=0.16,
            min_obj_clearance_m=0.082,
            min_corridor_clearance_m=0.070,
            min_hand_clearance_m=0.085,
            min_prop_spacing_m=0.095,
            edge_margin_m=0.05,
            seed_key="put_bottles_into_dustbin--0--distractors_dense_near",
        )
        self.assertEqual(len(dense), 6)
        near_zones = [p for p in dense if p.get("zone") == "near_ring"]
        self.assertGreaterEqual(len(near_zones), 2)
        for p in near_zones:
            self.assertLessEqual(p["min_obj_dist_m"], 0.165)

    def test_discover_clutter_respects_forbidden_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cat in ("bottle", "bowl", "cup", "book", "calculator", "can"):
                f = root / cat / "00000" / "object.usdz"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"fake-usdz")
            picked = visual_v2.discover_clutter_assets(
                root,
                preferred_categories=("bottle", "bowl", "cup", "book", "calculator", "can"),
                forbidden_categories=("bottle", "bowl"),
                count=3,
                seed_key="test-seed",
            )
            cats = [c for c, _ in picked]
            self.assertEqual(len(cats), 3)
            self.assertNotIn("bottle", cats)
            self.assertNotIn("bowl", cats)


class TestVisualV2Stage4CameraJitter(unittest.TestCase):
    def test_jittered_pose_magnitude_and_parity(self):
        pos0 = np.array([0.0, -0.55, 1.35])
        quat0 = np.array([0.85, 0.52678269, 0.0, 0.0])  # wxyz, unit norm
        quat0 /= np.linalg.norm(quat0)

        t_spec = (0.020, -0.022, 0.015)
        e_spec = (2.5, -3.0, 2.0)

        p_even, q_even = visual_v2.compute_jittered_pose_wxyz(pos0, quat0, t_spec, e_spec, layout=0)
        p_odd, q_odd = visual_v2.compute_jittered_pose_wxyz(pos0, quat0, t_spec, e_spec, layout=1)

        # Exact translation norm
        expected_norm = math.sqrt(sum(x * x for x in t_spec))
        self.assertAlmostEqual(float(np.linalg.norm(p_even - pos0)), expected_norm, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(p_odd - pos0)), expected_norm, places=6)
        # Opposite lateral x sign across even/odd layouts, same forward y & vertical z
        self.assertAlmostEqual(float((p_even - pos0)[0]), -float((p_odd - pos0)[0]), places=6)
        self.assertAlmostEqual(float((p_even - pos0)[1]), float((p_odd - pos0)[1]), places=6)
        self.assertAlmostEqual(float((p_even - pos0)[2]), float((p_odd - pos0)[2]), places=6)

        # Unit quaternion & realistic small angular delta (~4.4 deg)
        self.assertAlmostEqual(float(np.linalg.norm(q_even)), 1.0, places=6)
        r0 = Rotation.from_quat([quat0[1], quat0[2], quat0[3], quat0[0]])
        r1 = Rotation.from_quat([q_even[1], q_even[2], q_even[3], q_even[0]])
        ang_deg = math.degrees((r0.inv() * r1).magnitude())
        self.assertTrue(3.5 < ang_deg < 5.5, f"unexpected angle {ang_deg}")


class TestVisualV2ScoringAndContactSheet(unittest.TestCase):
    def test_dual_metric_scoring(self):
        def rec(group, base_task, variant, ok, completed, n_stages=3, status="scored"):
            return {
                "spec": {"group": group, "base_task": base_task, "variant": variant},
                "base_task": base_task,
                "variant": variant,
                "status": status,
                "success": ok,
                "completed": completed,
                "stages": ["s"] * n_stages,
            }

        records = [
            # Group 0: control passes; exposure passes; table fails; distractor passes; camera fails
            rec("g0", "bowl_pickup", "control", True, 3),
            rec("g0", "bowl_pickup", "exposure_low", True, 3),
            rec("g0", "bowl_pickup", "table_dark_slate", False, 2),
            rec("g0", "bowl_pickup", "distractors_clutter", True, 3),
            rec("g0", "bowl_pickup", "camera_jitter_mild", False, 1),
            # Group 1: control fails; exposure passes (must NOT count as joint pass!)
            rec("g1", "bowl_pickup", "control", False, 1),
            rec("g1", "bowl_pickup", "exposure_low", True, 3),
            rec("g1", "bowl_pickup", "table_dark_slate", False, 0),
            rec("g1", "bowl_pickup", "distractors_clutter", False, 1),
            rec("g1", "bowl_pickup", "camera_jitter_mild", False, 0, status="execution_error"),
        ]
        summary = visual_v2.score_visual_v2(records)
        # 8 pairs total; 4 had ctrl_pass (g0), of which 2 passed pert -> joint = 2/8 = 25%, retention = 2/4 = 50%
        self.assertEqual(summary["overall"]["pairs"], 8)
        self.assertEqual(summary["overall"]["ctrl_pass"], 4)
        self.assertEqual(summary["overall"]["joint_pass"], 2)
        self.assertEqual(summary["overall"]["joint_sr_pct"], 25.0)
        self.assertEqual(summary["overall"]["retention_pct"], 50.0)
        self.assertEqual(summary["by_stage"]["photometric"]["retention_pct"], 100.0)
        self.assertEqual(summary["by_stage"]["table_texture"]["retention_pct"], 0.0)
        self.assertEqual(summary["by_stage"]["distractors"]["retention_pct"], 100.0)
        self.assertEqual(summary["by_stage"]["camera_jitter"]["retention_pct"], 0.0)

    def test_contact_sheet_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            panels = [(f"v{i}", np.full((60, 80, 3), i * 30, dtype=np.uint8)) for i in range(6)]
            out = visual_v2_batch.make_contact_sheet(panels, Path(tmp) / "sheet.png", cols=3, tile_w=100, tile_h=80)
            self.assertTrue(out.is_file())
            with Image.open(out) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.size[0], 300)
                self.assertGreater(im.size[1], 200)


if __name__ == "__main__":
    unittest.main()
