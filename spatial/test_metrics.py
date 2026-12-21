import unittest
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from spatial.metrics import score
from spatial.protocol import CASES, LAYOUTS, LAYOUTS_BY_PAIR, MODELS, design
from spatial.report import aggregate
from spatial.geometry import charger_blade_margin


class SpatialContracts(unittest.TestCase):
    def frames(self):
        return [dict(step=i,x_mm=0.,y_mm=0.,z_mm=0.,tilt_deg=0.,yaw_error_deg=0.,
                     held=i==0,detached=i!=0,supported=i!=0,region=True,open=True) for i in range(65)]

    def test_design_is_paired_across_eight_real_layout_ids(self):
        rows=list(design())
        self.assertEqual(len({r["key"] for r in rows}),240)
        self.assertEqual(Counter(r["item"] for r in rows),{"3.1":120,"3.2":24,"3.3":48,"3.4":48})
        for item, objs in CASES.items():
            for obj in objs:
                expected = set(LAYOUTS_BY_PAIR.get((item, obj), LAYOUTS))
                actual = {r["layout"] for r in rows if r["item"] == item and r["object"] == obj}
                self.assertEqual(actual, expected, (item, obj))
                self.assertEqual(len(actual), 8, (item, obj))

    def test_placement_distinguishes_tilt_and_support(self):
        f=self.frames()
        self.assertTrue(score("3.1",f)["terminal"])
        f[-1]["tilt_deg"]=19.
        r=score("3.1",f)
        self.assertFalse(r["terminal"])
        self.assertTrue(r["ever"])
        f[-1].update(tilt_deg=0.,supported=False)
        self.assertFalse(score("3.1",f)["terminal"])

    def test_endpoint_overshoot(self):
        f=self.frames()
        f[-1]["x_mm"]=13.
        r=score("3.2",f)
        self.assertTrue(r["left_after_entry"])
        self.assertEqual(r["peak_distance_after_entry_mm"],13.)
        self.assertFalse(r["terminal"])

    def test_alignment_requires_holding(self):
        f=self.frames()
        self.assertFalse(score("3.3",f)["ever"])
        for row in f:
            row.update(held=True,detached=False,supported=False)
        self.assertTrue(score("3.3",f)["terminal"])

    def test_insertion_requires_interface_clearance_and_depth(self):
        f=self.frames()
        for row in f:
            row.update(held=True,engaged=True,z_mm=-9.,blade_margin_mm=.1)
        params=dict(two_blades=True,depth_range_mm=(7,14))
        self.assertTrue(score("3.4",f,**params)["terminal"])
        f[-1]["blade_margin_mm"]=-.1
        self.assertFalse(score("3.4",f,**params)["terminal"])
        f[-1].update(z_mm=0.,blade_margin_mm=.1)
        self.assertFalse(score("3.4",f,**params)["terminal"])

    def test_real_two_blade_measurements_reject_sideways_and_wide_starts(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        socket=Rotation.identity()
        r=Rotation.from_euler("x",90,degrees=True)
        zero=np.zeros(3)
        ideal=np.array([.04357,.00640,.025388])
        self.assertGreater(charger_blade_margin(ideal,r,zero,socket),0)
        self.assertLess(charger_blade_margin(ideal+[.002,0,0],r,zero,socket),0)
        sideways=Rotation.from_euler("z",90,degrees=True)*r
        self.assertLess(charger_blade_margin(ideal,sideways,zero,socket),0)

    def test_incomplete_or_unmeasured_trajectory_is_unscored(self):
        with self.assertRaises(ValueError): score("3.2",self.frames()[1:])
        f=self.frames()
        f[-1]["tilt_deg"]=float("nan")
        with self.assertRaises(ValueError): score("3.1",f)

    def test_only_complete_matched_checkpoints_contribute(self):
        case=next(c for c in design() if c["item"]=="3.2")
        frames=self.frames()
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for model,ckpt in MODELS.items():
                folder=root/model/case["key"]
                folder.mkdir(parents=True)
                starts={side+"_ee_pose":[0,0,0,1,0,0,0] for side in ("left","right")}
                proof=lambda i:dict(checkpoint=ckpt,seed=42+i,task_block_sha256="same")
                fw=[dict(step=i,proof=proof(i),state=starts) for i in (0,24,48)]
                (folder/"trajectory.json").write_text(json.dumps(dict(frames=frames,forwards=fw)))
                row=dict(case=case,model=model,status="scored",start=frames[0],goal=[0.,0.,0.],
                         metrics=score("3.2",frames))
                (folder/"result.json").write_text(json.dumps(row))
            self.assertEqual(aggregate([root])["items"]["3.2"]["paired"],1)
            row["goal"]=[.005,0.,0.]
            (folder/"result.json").write_text(json.dumps(row))
            self.assertEqual(aggregate([root])["items"]["3.2"]["paired"],0)
