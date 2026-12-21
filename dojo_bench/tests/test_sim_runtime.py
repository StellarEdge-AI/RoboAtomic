"""CPU unit tests for the self-contained `dojo_bench.sim_runtime` package."""
from __future__ import annotations

import pathlib
import tarfile
import tempfile
import unittest

import numpy as np

from dojo_bench.doctor import fetch_assets
from dojo_bench.sim_runtime import (
    core_worker,
    ee_chunk,
    embodiments,
    native_env,
    robodojo_adapter,
    scene_truth,
    urdf_model,
    ws_client,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestSimRuntimeSelfContained(unittest.TestCase):
    def test_zero_external_auriga_imports_in_repo(self):
        import ast

        leaks: list[str] = []
        for pkg in ("dojo_bench", "spatial", "extended", "scoring"):
            for p in sorted((REPO_ROOT / pkg).rglob("*.py")):
                tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name == "auriga" or alias.name.startswith("auriga."):
                                leaks.append(f"{p.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        if mod == "auriga" or mod.startswith("auriga."):
                            leaks.append(f"{p.relative_to(REPO_ROOT)}:{node.lineno}: from {mod} import ...")
        self.assertEqual(leaks, [], f"Found external auriga runtime dependencies: {leaks}")

    def test_embodiments_arx_x5(self):
        rb = embodiments.get_robodojo_robot("arx-x5")
        self.assertEqual(rb.robot.robot_model_id, "arx-x5")
        self.assertEqual(pathlib.Path(rb.urdf_path).as_posix(), "Assets/Robots/x5/X5A.urdf")
        self.assertEqual(pathlib.Path(rb.environment_config_path).as_posix(), "env_cfg/arx_x5.yml")

    def test_ee_chunk_native_policy_frame(self):
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        raw = {
            "vision": {cam: {"color": img} for cam in ee_chunk.POLICY_CAMERAS},
            "state": {
                "left_ee_pose": [0, 0, 0, 1, 0, 0, 0],
                "right_ee_pose": [0, 0, 0, 1, 0, 0, 0],
                "left_ee_joint_state": [1.0],
                "right_ee_joint_state": [1.0],
            },
            "instruction": "Test instruction",
        }
        imgs, vals, inst = ee_chunk.native_policy_frame(raw)
        self.assertEqual(set(imgs), set(ee_chunk.POLICY_CAMERAS))
        self.assertEqual(vals["left_ee_pose"].shape, (7,))
        self.assertEqual(inst, "Test instruction")

    def test_ws_client_validate_actions(self):
        row = {
            "left_ee_pose": [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0],
            "right_ee_pose": [0.1, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [1.0],
        }
        out = ws_client.validate_actions([row] * 16, minimum=16)
        self.assertEqual(len(out), 16)

    def test_native_env_host_array_and_profiles(self):
        arr = np.array([1.0, 2.0])
        self.assertTrue(np.array_equal(native_env.host_array(arr), arr))
        self.assertTrue(native_env.has_calibration(native_env.ACTOR_PROFILE))
        self.assertFalse(native_env.allows_depth(native_env.ACTOR_PROFILE))
        self.assertTrue(native_env.allows_depth("rgb_depth_proprio_calibrated_v1"))

    def test_core_worker_prompt_and_bundled_fixtures(self):
        prompt = core_worker.format_core_prompt(
            {
                "recipe": {
                    "public_task_instruction": "Stack the three bowls together.",
                    "atomic_instruction": "left arm: Move toward the bowl.",
                    "prompts": {
                        "full": "Robot: x. Task: Stack.\nSubtask context (ordered): Approach the bowl.\nAtomic: x"
                    },
                }
            }
        )
        self.assertEqual(
            prompt.splitlines(),
            [
                "Global Task: Stack the three bowls together.",
                "Sub Task: Approach the bowl.",
                "Atom Task: left arm: Move toward the bowl.",
            ],
        )

        # Verify all 14 preparation fixtures are bundled in core_schedules.tar.gz
        tar_path = REPO_ROOT / "dojo_bench" / "assets" / "core_schedules.tar.gz"
        with tarfile.open(tar_path, "r:gz") as tf:
            fixtures = [m.name for m in tf.getmembers() if m.name.startswith("fixtures/start-")]
        self.assertEqual(len(fixtures), 14)

        with tempfile.TemporaryDirectory() as td:
            dest = pathlib.Path(td)
            res = fetch_assets(None, dest)
            self.assertTrue(res["ok"])
            rows = core_worker.load_fixture_rows(dest, "ten-cover_blocks")
            self.assertGreater(len(rows), 0)

    def test_core_worker_physx_bilateral_contact_gating(self):
        def _mk_frame(step: int, jaw: float, obj_z: float) -> dict:
            return {
                "native_step": step,
                "evidence_valid": True,
                "robot": {
                    "left": {
                        "link6_position_m": [0.0, 0.0, 0.85],
                        "link6_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "grasp_center_m": [0.0, 0.0, 0.80],
                        "gripper_position_m": [jaw / 2.0, -jaw / 2.0],
                    },
                    "right": {
                        "link6_position_m": [0.3, 0.0, 0.85],
                        "link6_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "grasp_center_m": [0.3, 0.0, 0.80],
                        "gripper_position_m": [0.04, -0.04],
                    },
                },
                "objects": [
                    {"inst": "cup_1", "type": "rigid", "centroid_m": [0.0, 0.0, obj_z]},
                ],
            }

        sched_vs = {"recipe": {"kind": "grasp", "target_instance": "cup_1"}}
        frames = [_mk_frame(0, 0.08, 0.80)] + [_mk_frame(i, 0.06, 0.80) for i in range(1, 17)]
        # Fake grasp (air-closing right next to target, zero PhysX finger contact) MUST fail
        beh_air, grasp_air = core_worker._score_verb_switch(frames, sched_vs, "left", [(0, 0, 1)] * 16)
        self.assertIs(beh_air["grasp"], False)
        self.assertFalse(grasp_air["terminal"])
        self.assertEqual(grasp_air["first_objects"], [])
        # Single-finger brush MUST fail
        beh_one, grasp_one = core_worker._score_verb_switch(frames, sched_vs, "left", [(2, 0, 1)] * 16)
        self.assertIs(beh_one["grasp"], False)
        self.assertFalse(grasp_one["terminal"])
        # Genuine bilateral PhysX contact MUST pass and emit canonical scorer schema
        beh_bi, grasp_bi = core_worker._score_verb_switch(frames, sched_vs, "left", [(2, 3, 1)] * 16)
        self.assertIs(beh_bi["grasp"], True)
        self.assertTrue(grasp_bi["terminal"])
        self.assertEqual(grasp_bi["target"], "cup_1")
        self.assertEqual(grasp_bi["first_objects"], ["cup_1"])

        # Lift primitive requires bilateral contact + off-support + z >= 25mm
        sched_lift = {"recipe": {"kind": "lift", "target_instance": "cup_1"}}
        frames_lift = [_mk_frame(0, 0.05, 0.80)] + [_mk_frame(i, 0.05, 0.84) for i in range(1, 17)]
        res_ok = core_worker._score_contact_primitive(frames_lift, sched_lift, "left", [(2, 2, 0)] * 16)
        self.assertTrue(res_ok["attained"])
        self.assertTrue(res_ok["retention"]["continuous_bilateral"])
        res_no_bi = core_worker._score_contact_primitive(frames_lift, sched_lift, "left", [(0, 0, 0)] * 16)
        self.assertFalse(res_no_bi["attained"])
        self.assertFalse(res_no_bi["retention"]["continuous_bilateral"])

    def test_module_symbols_exposed(self):
        self.assertTrue(hasattr(robodojo_adapter, "RoboDojoAdapter"))
        self.assertTrue(hasattr(robodojo_adapter, "create_environment"))
        self.assertTrue(hasattr(scene_truth, "SceneTruthRecorder"))
        self.assertTrue(hasattr(urdf_model, "urdf_manifest"))


if __name__ == "__main__":
    unittest.main()
