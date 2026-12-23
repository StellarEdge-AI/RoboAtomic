"""Unit and offline-reproduction parity tests for RoboAtomic (718 settings, 6 dimensions, 17 models)."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from dojo_bench.cli import main as cli_main
from dojo_bench.manifest import iter_cases, load_manifest, validate_manifest
from dojo_bench.scorer import format_table, score_run_dirs
from extended import dual_relaxed
from spatial.native import SPATIAL_FULL_PROMPTS, format_spatial_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "results" / "runs"
SCORECARD_PATH = REPO_ROOT / "results" / "scorecard_17models.json"


class TestRoboAtomicBenchmark(unittest.TestCase):
    def test_manifest_718_settings(self):
        data = load_manifest()
        self.assertEqual(validate_manifest(data), [])
        self.assertEqual(
            data["counts"],
            {
                "verb_switch": 140,
                "contact_primitives": 80,
                "spatial": 240,
                "long_dual": 150,
                "visual_stress": 108,
                "total": 718,
            },
        )
        self.assertEqual(len(iter_cases(data, "all")), 718)
        self.assertEqual(len(iter_cases(data, "visual_stress")), 108)
        sp_cats = {r["category"] for r in data["suites"]["spatial"]}
        self.assertEqual(sp_cats, {"place", "stop", "orient", "insert"})

    def test_spatial_full_prompt_formatting(self):
        self.assertEqual(len(SPATIAL_FULL_PROMPTS), 10)
        for (item, obj) in SPATIAL_FULL_PROMPTS:
            case = {"item": item, "object": obj, "instruction": "Perform the atomic motion."}
            full_p = format_spatial_prompt(case, "left", mode="full")
            self.assertIn("Global Task:", full_p)
            self.assertIn("Sub Task:", full_p)
            self.assertIn("Atom Task: left arm: Perform the atomic motion.", full_p)
            l1_p = format_spatial_prompt(case, "right", mode="l1")
            self.assertEqual(l1_p, "Atom Task: right arm: Perform the atomic motion.")

    def test_dual_relaxed_invariants(self):
        dual_relaxed._self_test()

    def test_17model_offline_reproduction_exact_parity(self):
        self.assertTrue(SCORECARD_PATH.is_file())
        self.assertTrue(RUNS_DIR.is_dir())
        archived = json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))
        run_dirs = sorted(p for p in RUNS_DIR.iterdir() if p.is_dir())
        self.assertEqual(len(run_dirs), 17)

        rebuilt = score_run_dirs(run_dirs, mode="common")
        self.assertEqual(set(rebuilt["total"].keys()), set(archived["total"].keys()))
        for m, exp_tot in archived["total"].items():
            self.assertAlmostEqual(rebuilt["total"][m], exp_tot, places=5)
        for dk in ("D1", "D2", "D3", "D4", "D5", "D6"):
            for m, exp_v in archived["dimensions"][dk]["scores"].items():
                self.assertAlmostEqual(rebuilt["dimensions"][dk]["scores"][m], exp_v, places=5)

        # Verify Auriga-Atom leads overall (45.97) and ranks #1 / tied-#1 on all 6/6 dimensions
        self.assertAlmostEqual(rebuilt["total"]["auriga_atom"], 45.97, places=2)
        best_overall = max(rebuilt["total"], key=lambda k: rebuilt["total"][k])
        self.assertEqual(best_overall, "auriga_atom")
        for dk in ("D1", "D2", "D3", "D4", "D5", "D6"):
            best_v = max(rebuilt["dimensions"][dk]["scores"].values())
            self.assertAlmostEqual(rebuilt["dimensions"][dk]["scores"]["auriga_atom"], best_v, places=5)

        md = format_table(rebuilt, markdown=True)
        self.assertIn("auriga_atom", md)
        self.assertIn("D6 Bimanual (20%)", md)

    def test_cli_validate_and_score(self):
        self.assertEqual(cli_main(["validate"]), 0)
        self.assertEqual(cli_main(["score", "--runs-root", str(RUNS_DIR), "--format", "table"]), 0)

    def test_runner_build_jobs_all_four_tracks_and_multiseed(self):
        import tempfile
        from dojo_bench.runner import build_jobs, run_benchmark

        data = load_manifest()
        all_cases = iter_cases(data, "all")
        jobs = build_jobs(all_cases, core_done={}, spatial_done={}, extended_done={}, visual_done={})
        kinds = {}
        for k, _, _ in jobs:
            kinds[k] = kinds.get(k, 0) + 1
        self.assertEqual(kinds["core"], 220)
        self.assertEqual(kinds["spatial"], 80)
        self.assertEqual(kinds["visual_stress"], 12)
        self.assertGreater(kinds["extended"], 0)

        # Seed > 0 on long_dual schedules only family=="long" (D4 multi-seed)
        ld_cases = iter_cases(data, "long_dual")
        s1_jobs = build_jobs(ld_cases, core_done={}, spatial_done={}, extended_done={}, seed=1)
        self.assertTrue(all(j[0] == "extended" for j in s1_jobs))
        s1_keys = [k for _, _, spec in s1_jobs for k in spec["keys"]]
        self.assertEqual(len(s1_keys), 50)
        self.assertTrue(all(k.startswith("long-") for k in s1_keys))

        # Dry-run CLI covering all 4 tracks
        with tempfile.TemporaryDirectory() as td:
            plan = run_benchmark(
                out_dir=Path(td),
                model_name="dry_test_policy",
                policy_urls=["ws://127.0.0.1:19950"],
                suite="all",
                dry_run=True,
            )
            self.assertEqual(plan["total_selected"], 718)
            self.assertEqual(plan["visual_jobs"], 12)

    def test_scorer_reads_raw_visual_v2_batch_dir_fallback(self):
        import tempfile
        from dojo_bench.scorer import load_run_dir, _score_visual_stress_single_seed

        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "custom_pol"
            (rd / "visual_stress" / "vis2-bowl-pickup-l0-control--custom_pol").mkdir(parents=True)
            (rd / "visual_stress" / "vis2-bowl-pickup-l0-exposure_dark--custom_pol").mkdir(parents=True)
            (rd / "visual_stress" / "vis2-bowl-pickup-l0-control--custom_pol" / "result.json").write_text(
                json.dumps({"case_id": "vis2-bowl-pickup-l0-control", "base_task": "bowl_pickup", "layout": 0, "variant": "control", "status": "scored", "success": True}),
                encoding="utf-8",
            )
            (rd / "visual_stress" / "vis2-bowl-pickup-l0-exposure_dark--custom_pol" / "result.json").write_text(
                json.dumps({"case_id": "vis2-bowl-pickup-l0-exposure_dark", "base_task": "bowl_pickup", "layout": 0, "variant": "exposure_dark", "status": "scored", "success": True}),
                encoding="utf-8",
            )
            loaded = load_run_dir(rd)
            self.assertIn(0, loaded["visual_stress_seeds"])
            res = _score_visual_stress_single_seed(loaded["visual_stress_seeds"][0])
            self.assertEqual(res["macro_joint_sr"], 100.0)

    def test_dual_relaxed_directory_input(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "dual--left_receiver--0--my_policy"
            d.mkdir(parents=True)
            f0 = dict(
                step=0, receiver_error_mm=200.0, follower_error_mm=220.0, relative_error_mm=180.0,
                left_open_mm=80.0, right_open_mm=80.0, left_progress_mm=0.0, right_progress_mm=0.0,
                obj_max_lift_mm=0.0, obj_max_drift_mm=0.0, settled_window=False,
            )
            (d / "result.json").write_text(
                json.dumps({"case_id": "dual--left_receiver--0", "model": "my_policy", "status": "scored", "frames": [dict(f0, step=i) for i in range(65)]}),
                encoding="utf-8",
            )
            res = dual_relaxed.score_model(Path(td))
            self.assertEqual(res["n_cases"], 1)
            self.assertEqual(res["overall"]["relaxed_score"], 0.0)

    def test_readme_tables_match_scorecard_digit_for_digit(self):
        import re

        sc = json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))
        dims = sc["dimensions"]
        for fname in ("README.md", "README_zh.md"):
            txt = (REPO_ROOT / fname).read_text(encoding="utf-8")
            seen = set()
            for line in txt.splitlines():
                m = re.search(r"\(`([a-z0-9_]+)`\)", line)
                if not m or m.group(1) not in sc["total"]:
                    continue
                mod = m.group(1)
                seen.add(mod)
                cols = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
                expected = [
                    f"{sc['total'][mod]:.2f}",
                    f"{dims['D1']['scores'][mod]:.2f}",
                    f"{dims['D2']['scores'][mod]:.2f}",
                    f"{dims['D3']['scores'][mod]:.2f}",
                    f"{dims['D4']['details'][mod]['score']['mean']:.2f} ± {dims['D4']['details'][mod]['score']['std']:.2f}",
                    f"{dims['D5']['details'][mod]['macro_joint_sr']['mean']:.2f} ± {dims['D5']['details'][mod]['macro_joint_sr']['std']:.2f}",
                    f"{dims['D6']['scores'][mod]:.2f}",
                    f"{dims['D6']['d6a_isolation'][mod]:.2f}",
                    f"{dims['D6']['d6b_dual_relaxed'][mod]:.2f}",
                ]
                self.assertEqual(cols[3:12], expected, f"{fname} mismatch for {mod}")
            self.assertEqual(seen, set(sc["total"].keys()), f"{fname} missing models")


if __name__ == "__main__":
    unittest.main()
