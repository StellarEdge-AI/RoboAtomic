"""Recheck the recorded policy inputs, acknowledgments and spatial scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from spatial.metrics import score
from spatial.protocol import MODELS
from spatial.report import aggregate,read


def audit(roots):
    verified=Counter()
    skipped=Counter()
    for root in roots:
        faults=read(root/"render-faults.json") if (root/"render-faults.json").is_file() else {}
        for f in root.glob("*/*/result.json"):
            row=read(f)
            case,model=row["case"],row["model"]
            if row["status"]!="scored":
                skipped[row["status"]]+=1
                continue
            cutoff=faults.get(case["item"]+"/"+case["object"])
            if cutoff and f.stat().st_mtime>=cutoff:
                skipped["render_fault"]+=1
                continue
            t=read(f.with_name("trajectory.json"))
            params={}
            if case["item"]=="3.4":
                params=(dict(two_blades=True,depth_range_mm=[7,14]) if case["object"]=="charger"
                        else dict(shaft_radius_mm=13.971,clearance_mm=14.912,depth_range_mm=[15,55]))
            if score(case["item"],t["frames"],**params)!=row["metrics"]:
                raise ValueError("rescoring mismatch: "+str(f))
            prompts={hashlib.sha256(("Atom Task: "+s+" arm: "+case["instruction"]).encode()).hexdigest()
                     for s in ("left","right")}
            if [v["step"] for v in t["forwards"]]!=[0,24,48]:
                raise ValueError("unexpected inference cadence: "+str(f))
            for v in t["forwards"]:
                proof=v["proof"]
                if (proof["checkpoint"]!=MODELS[model] or proof["seed"]!=42+v["step"] or
                        proof["commit"]!="ca15093" or proof["task_block_sha256"] not in prompts):
                    raise ValueError("policy acknowledgment mismatch: "+str(f))
            for camera in ("cam_head","cam_left_wrist","cam_right_wrist"):
                pixels=np.asarray(Image.open(f.with_name(camera+".png")).convert("RGB"))
                if hashlib.sha256(pixels.tobytes()).hexdigest()!=t["forwards"][0]["rgb"][camera]:
                    raise ValueError("first observation RGB mismatch: "+str(f))
            verified[model]+=1
    result=aggregate(roots)
    return dict(verified_executions=dict(verified),verified_forwards=3*sum(verified.values()),
                verified_policy_steps=64*sum(verified.values()),excluded_attempts=dict(skipped),
                paired={k:v["paired"] for k,v in result["items"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_root",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    roots=[d for d in args.run_root.iterdir() if (d/"controller.log").is_file()]
    result=audit(roots)
    if args.out:args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
