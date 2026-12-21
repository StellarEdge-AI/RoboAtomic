from copy import deepcopy
from collections import defaultdict
from hashlib import sha256
import json
import base64
from io import BytesIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import av
import numpy as np
from PIL import Image

from extended import report, visual_case
from extended.test_visual_case import Scene


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src = Path(report.__file__).parent
        self.rgb = {c:"a"*64 for c in report.CAMERAS}
        self.sha = sha256(b"".join(p.read_bytes() for p in sorted(
            (self.src/"worker.py",self.src/"visual_case.py")))).hexdigest()
        self.record_video(0)

    def record_video(self,initial):
        video = av.open(str(self.root/"clip.mp4"),"w")
        stream=video.add_stream("libx264",rate=8)
        stream.width,stream.height,stream.pix_fmt=64,64,"yuv420p"
        for i in range(65):
            frame=av.VideoFrame.from_ndarray(np.full((64,64,3),(initial+i*3)%255,np.uint8),format="rgb24")
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
        video.close()
        self.digest=report.sha((self.root/"clip.mp4").read_bytes())

    def trial(self,variant,model):
        scene=Scene()
        case=visual_case.prepare(scene,scene,0,variant,None)
        frames=[case.observe(0)]
        scene.left[1]=-.10 if variant!="warm_white_balance" else -.13
        changes=[]
        for i in range(1,65):
            f=case.observe(i)
            frames.append(f)
            if case.advance(f):
                changes.append({"step":i,"stage":case.stage})
        row={arm+key:values for arm in ("left","right") for key,values in
             (("_ee_pose",[0,0,0,0,0,0,1]),("_ee_joint_state",[1]))}
        forwards=[]
        for step in [0,24,48]:
            proof=dict(checkpoint=report.MODELS[model],seed=42+step,commit="ca15093",
                       task_block_sha256=report.sha(case.prompt().encode()))
            forwards.append(dict(step=step,stage=0,prompt=case.prompt(),proof=proof,
                                 rgb=self.rgb if variant=="control" else {c:"b"*64 for c in report.CAMERAS},
                                 recent=list(range(0,step,4)),anchors=[] if step==0 else [0],actions=[row]*32))
        return dict(family="visual",variant=variant,layout=0,model=model,status="scored",task=visual_case.TASK,
                    source_sha256=self.sha,stages=case.stages,frames=frames,original_rgb=self.rgb,steps=64,
                    success=case.done,stop="success" if case.done else "horizon",completed=case.stage,
                    forwards=forwards,changes=changes,video_sha256=self.digest)

    def store(self,raw):
        dest=self.root/f"visual--{raw['variant']}--0--{raw['model']}"
        dest.mkdir(exist_ok=True)
        (dest/"result.json").write_text(json.dumps(raw),encoding="utf8")
        shutil.copyfile(self.root/"clip.mp4",dest/"head.mp4")

    def test_all_six_conditions_one_layout_and_lost_trial(self):
        for variant in visual_case.VARIANTS:
            for model in report.MODELS:
                self.store(self.trial(variant,model))
        data=report.rebuild(self.root,[self.src])["families"]["visual"]
        self.assertEqual(data["paired"],3)
        self.assertEqual(data["robust_layouts"],[0])
        lost=next(x for x in data["metrics"] if x["label"]=="暖白平衡 · 原始达标、扰动后失去")
        self.assertEqual((lost["n"],lost["vla50k"],lost["vla100k"]),(1,1,1))
        bad=self.trial("warm_white_balance","vla50k")
        bad["forwards"][-1]["proof"]["checkpoint"]="other checkpoint"
        self.store(bad)
        data=report.rebuild(self.root,[self.src])["families"]["visual"]
        self.assertEqual(data["paired"],2)
        self.assertEqual(data["robust_layouts"],[])
        self.assertEqual(data["coverage"]["vla50k"]["invalid_evidence"],1)

    def test_xor_between_models_or_conditions_rejected_by_pose(self):
        f=self.trial("control","vla50k")["frames"][0]
        a=dict(start=f,source_sha256=self.sha)
        b=deepcopy(a)
        b["start"]["pair_pose"][0]+=.005
        self.assertTrue(report.pair_error(a,b,"visual"))

    def test_visual_degradation_compared_only_at_matched_renderings(self):
        for v in visual_case.VARIANTS:
            if v=="warm_white_balance":
                self.record_video(70)
            for model in report.MODELS:
                self.store(self.trial(v,model))
        vis=report.rebuild(self.root,[self.src])["families"]["visual"]
        self.assertEqual(vis["paired"],3)
        self.assertEqual(vis["robust_layouts"],[])
        self.assertGreater(vis["robust_images"]["by_layout"][0]["vla50k_warm_white_balance"],8)

    def test_video_finishes_at_expected_frame_and_sha(self):
        with self.assertRaisesRegex(ValueError,"frame count"):
            report.verified_video(self.root/"clip.mp4",64,self.digest)
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            report.verified_video(self.root/"clip.mp4",65,"9"*64)

    def test_preparation_only_change_is_compatible_but_action_change_is_not(self):
        proto=[]
        for n in range(3):
            src=self.root/str(n)
            src.mkdir()
            shutil.copyfile(self.src/"visual_case.py",src/"visual_case.py")
            code=(self.src/"worker.py").read_text("utf8")
            if n==1:
                code+="\n# Updated bootstrap driver only.\n"
            elif n==2:
                original = "(official.replan if official else 24)"
                self.assertEqual(code.count(original), 1)
                code = code.replace(original, "(official.replan if official else 16)")
            (src/"worker.py").write_text(code,encoding="utf8")
            entries=report.source_registry([src])["control"]
            digest,meta=next(iter(entries.items()))
            proto.append((digest,meta["protocol_sha256"]))
        self.assertNotEqual(proto[0][0],proto[1][0])
        self.assertEqual(proto[0][1],proto[1][1])
        self.assertNotEqual(proto[0][1],proto[2][1])

    def test_fixed_visual_scene_requires_same_snapshot_and_three_views(self):
        f=self.trial("control","vla50k")["frames"][0]
        buffer=BytesIO()
        Image.new("RGB",(80,60),color=(80,80,80)).save(buffer,format="PNG")
        encoded=base64.b64encode(buffer.getvalue()).decode()
        data=dict(version=1,scene_id="shared",snapshot_sha256=self.sha,warmup_physics=6,warmup_render=3,
                  reference_rgb=self.rgb,raw_thumbnail_mae={k:0.0 for k in self.rgb},
                  raw_thumbnails={k:encoded for k in self.rgb})
        metadata,thumbs=report.fixed_metadata(data)
        a=dict(start=f,source_sha256=self.sha,fixed_visual_scene=metadata,_raw_thumbs=thumbs)
        b=deepcopy(a)
        self.assertIsNone(report.pair_error(a,b,"visual"))
        b["_raw_thumbs"]["cam_right_wrist"]+=10
        self.assertIn("cam_right_wrist",report.pair_error(a,b,"visual"))
        b["fixed_visual_scene"]["scene_id"]="different"
        self.assertIn("固定视觉场景来源",report.pair_error(a,b,"visual"))

    def test_rendezvous_roles_must_share_marker_and_scene(self):
        observed=defaultdict(dict)
        thumbs={c:np.zeros((60,80,3)) for c in report.CAMERAS}
        fixed=dict(scene_id="one",snapshot_sha256=self.sha,reference_rgb=self.rgb,warmup_physics=12,
                   warmup_render=48,target_world_m=[0.,0.,.92],cross_world_m=[0.,0.,.8],gap_m=.12)
        for r in ("left","right"):
            variant=r+"_receiver"
            goals=([0.,0.,.92,.12,0.,.92] if r=="left" else [-.12,0.,.92,0.,0.,.92])
            by_model={}
            for m in report.MODELS:
                by_model[m]=dict(variant=variant,source_sha256=self.sha,
                                 fixed_rendezvous_scene=deepcopy(fixed),_raw_thumbs=thumbs,
                                 start=dict(receiver=r,pair_pose=[-.2,0.,.94,.2,0.,.94]+goals))
            observed[0][variant]=by_model
        self.assertEqual(report.rendezvous_comparison(observed)[0],[0])
        changed=observed[0]["right_receiver"]["vla100k"]
        changed["fixed_rendezvous_scene"]["target_world_m"][0]=.01
        layouts,omitted,_=report.rendezvous_comparison(observed)
        self.assertEqual(layouts,[])
        self.assertIn("蓝色目标",omitted[0])


if __name__=="__main__":
    unittest.main()
