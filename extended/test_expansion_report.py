import unittest
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from extended import expansion_report as report
from extended import expansion_visual


class ExpandedReportTest(unittest.TestCase):
    def sample(self, value=0):
        first=np.full((120,160,3),value,dtype=np.uint8)
        raw={k:report.thumbnail(first) for k in report.CAMERAS}
        public=dict(scene_id="s",snapshot_sha256="a",source_sha256="b",stage_prompts=["hover"])
        checks=dict(raw=raw,pose=np.zeros((4,3)),bindings={"arm":"left"},first=first,module=expansion_visual)
        return public,checks

    def test_contrast_checks_all_four_but_only_its_own_condition(self):
        variants=["control","grayscale","low_resolution"]
        rows=[dict(key=k,group="g",variant=k,task="task",layout=1) for k in variants]
        checks={k:{m:self.sample() for m in report.MODELS} for k in variants}
        checks["grayscale"]["vla100k"][0]["scene_id"]="other"
        comparisons,excluded=report.visual_pairs(rows,checks)
        self.assertEqual([c["variant"] for c in comparisons],["low_resolution"])
        self.assertEqual([c["variant"] for c in excluded],["grayscale"])

    def test_valid_primary_control_separate_from_supplemental_anchor(self):
        rows=[dict(key="control",group="g",variant="control",task="task",layout=1),
              dict(key="gray",group="g",variant="grayscale",task="task",layout=1,origin="supplemental")]
        anchor=dict(rows[0],key="supplemental:control",origin="supplemental_anchor")
        checks={k:{m:self.sample() for m in report.MODELS} for k in ("control","gray",anchor["key"])}
        for m in report.MODELS:
            checks["control"][m][0]["scene_id"]="primary"
        comparisons,reasons=report.visual_pairs(rows,checks)
        self.assertEqual(len(comparisons),0)
        comparisons,reasons=report.visual_pairs(rows,checks,[anchor])
        self.assertEqual(comparisons[0]["control_key"],anchor["key"])
        self.assertEqual(comparisons[0]["changed_key"],"gray")
        self.assertFalse(reasons)

    def test_same_model_pair_also_checks_held_geometry_and_raw_image(self):
        a=self.sample()
        for change in ("pose","bindings","raw"):
            b=deepcopy((a[0],{k:v for k,v in a[1].items() if k!="module"}))
            if change=="pose":
                b[1]["pose"][2,2]=.0041
            elif change=="bindings":
                b[1]["bindings"]["arm"]="right"
            else:
                b[1]["raw"]["cam_right_wrist"][:]=10
            self.assertTrue(report.pair_error([a,b]))

    def test_checked_source_keys_cover_original_archive(self):
        self.assertEqual(set(report.INITIAL_PROTOCOL),set(report.MODULES))
        for digest in report.INITIAL_PROTOCOL.values():
            self.assertRegex(digest,"^[a-f0-9]{64}$")

    def test_native_bootstrap_failure_has_no_predictions_or_observations(self):
        keys=[("c",k) for k in report.MODELS]
        records=[dict(case_id=i,model=m,status="preparation_error",forwards=[],frames=[],
                      error="UnStableError",traceback="at check_layout_stability") for i,m in keys]
        self.assertTrue(report.premodel_failure(records,keys))
        records[0]["forwards"]=[{"step":0}]
        self.assertFalse(report.premodel_failure(records,keys))

    def test_supplement_requires_prior_missing_model_and_refuses_execution_error(self):
        spec=next(s for s in report.expansion_long.CASES if s["task"]=="deposit_coin")
        key=spec["id"]
        with TemporaryDirectory() as folder:
            primary=Path(folder)/"primary"
            supplemental=Path(folder)/"pairs"
            supplemental.mkdir()
            manifest={"run_root":"runs/example","cases":{}}
            def make_gate(bad_side):
                members={}
                for i,m in enumerate(report.MODELS):
                    status=bad_side if i else "scored"
                    rec=dict(family="long",task=spec["task"],layout=spec["layout"],model=m,case_id=key,
                             status=status,frames=[],forwards=[],error="restore mismatch: angular_velocity")
                    stem=key+"--"+m
                    p=primary/stem/"attempts/runs/result.json"
                    p.parent.mkdir(exist_ok=True,parents=True)
                    p.write_text(json.dumps(rec),encoding="utf-8")
                    digest=report.sha(p.read_bytes())
                    members[m]=dict(status=[status],records=[dict(path="runs/"+stem+"/result.json",sha256=digest)],
                                    missing_before_policy=status=="preparation_error")
                    manifest["cases"][stem]=dict(attempts={"runs":{"sha256":digest}})
                cohort=dict(family="long",task=spec["task"],layout=spec["layout"],targets=[key],members={key:members})
                p=supplemental/"source-manifest.json"
                p.write_text(json.dumps(dict(intent="paired completion",primary=manifest["run_root"],cohorts=[cohort])),
                             encoding="utf-8")
                return {"files":{p.name:{"sha256":report.sha(p.read_bytes())}}}
            self.assertEqual(report.supplementation_plan(primary,manifest,supplemental,make_gate("preparation_error")),
                             {key:"target"})
            with self.assertRaises(ValueError):
                report.supplementation_plan(primary,manifest,supplemental,make_gate("execution_error"))

    def test_exact_restore_compares_recorded_twists_and_camera_readback(self):
        delta=dict.fromkeys(report.RESTORE_LIMITS,0.)
        pose={"position":0.,"angle_deg":0.}
        physical={"digit":dict(position=[.1,0,0],quaternion=[1,0,0,0],
                               linear_velocity=[0,0,0],angular_velocity=[0,.3,0])}
        readback=dict(prime_displacement=pose,saved_to_rendered_delta=delta)
        prep=dict(version="exact-native-rigid-v1",source_sha256=report.EXACT_HELPER,
                  physics_steps_before_snapshot=240,observed_tail_steps=24,native_actions=0,contact_prime_steps=12,
                  render_refresh_after_write=48,tail_max_pose_delta=pose,preflight_restore_delta=delta,
                  readback=readback,measured_initial_rigid=physical)
        info=dict(preparation=prep,exact_readback=readback)
        snapshot=dict(preparation=prep,physics={"rigid":deepcopy(physical)})
        report.exact_preparation(info,snapshot)
        snapshot["physics"]["rigid"]["digit"]["angular_velocity"]=[0,0,0]
        with self.assertRaises(ValueError):
            report.exact_preparation(info,snapshot)

    def test_highest_displayed_digit_is_independent_of_asset_family(self):
        first=dict(target="digit_1",target_instance="number_19_2",target_category="number",destination_category="cube_cushion",
                   destination_instance="cube_cushion_1_7",destination="mat_0",arm="right")
        record=dict(frames=[first],stages=["approach","lift","place_and_release"])
        snap=dict(physics={"rigid":dict.fromkeys(["number_25_1","number_19_2","number_3_3"])})
        objects=[dict(category="number",category_idx=n,label=f"digit_{i}") for i,n in enumerate([25,19,3])]
        objects.extend(dict(category="cube_cushion",label=f"mat_{i}",default_pos=[-.2+i*.1,0,0]) for i in (1,0))
        layout={"sha256":"1"*64,"objects":objects}
        texts=report.digit_prompts(record,snap,report.expansion_long,layout)
        self.assertTrue(all("the digit 9" in p and "the leftmost square mat" in p for p in texts))
        first["target_instance"]="number_25_1"
        with self.assertRaises(ValueError):
            report.digit_prompts(record,snap,report.expansion_long,layout)
        first.update(target_instance="number_19_2",destination="mat_1")
        with self.assertRaises(ValueError):
            report.digit_prompts(record,snap,report.expansion_long,layout)
