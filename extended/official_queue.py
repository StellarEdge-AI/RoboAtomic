"""Dispatch the existing 50/50/50 extended designs for a pair of live policies."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from extended.expansion_batch import catalog


def jobs(root):
    output=root/"base"
    for layout in range(8):
        for family,module,variant in (("long",None,"held_block"),("long","pickup","bowl_pickup"),
                                      ("dual","transfer","block_handoff")):
            yield f"{family}-{variant}-{layout}",["extended.worker","--family",family,"--out",str(output),
                  "--layout",str(layout),*(["--module",module] if module else [])]
        for name in ("visual_batch","rendezvous_batch"):
            yield f"{name}-{layout}",["extended."+name,"--out",str(output),"--layout",str(layout)]
    for family in ("long","visual","dual"):
        _,cases=catalog(family)
        for task,layout in sorted({(s["task"],s["layout"]) for s in cases}):
            yield f"{family}-{task}-{layout}",["extended.expansion_batch","--family",family,
                  "--task",task,"--layout",str(layout),"--lane","extra"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--gpus",required=True,type=int,nargs="+")
    p.add_argument("--independent-only",action="store_true")
    args=p.parse_args()
    from dojo_bench.sim_runtime.ws_client import XPolicyLabClient
    from spatial.official_policy import WALL,VPP
    from spatial.protocol import MODELS
    from websockets.exceptions import ConnectionClosed, InvalidHandshake
    urls=json.loads((args.root/"urls.json").read_bytes())
    allowed = [{WALL}] if args.independent_only else [{WALL,VPP}, set(MODELS)]
    if set(urls) not in allowed:
        p.error("use the WALL/VPP2 pair, the vla50k/vla100k pair, or WALL alone with --independent-only")
    for model in urls:
        while True:
            try:
                c=XPolicyLabClient(urls[model],evaluation_id="extended",trial_id="readiness",timeout_s=15)
            except (TimeoutError,OSError,ConnectionClosed,InvalidHandshake):
                time.sleep(30)
                continue
            try:
                if model in (WALL,VPP) and c.hello["server"]!=("wall_x" if model==WALL else VPP):
                    raise ValueError("wrong policy endpoint")
            finally:
                c.close()
            break
    pending=deque((key,cmd) for key,cmd in jobs(args.root)
                  if not args.independent_only or cmd[0]=="extended.worker")
    live={}
    failed=[]
    logs=args.root/"logs"
    logs.mkdir(exist_ok=True)
    while pending or live:
        for gpu,(proc,key) in list(live.items()):
            if proc.poll() is not None:
                print("exit",key,proc.returncode,flush=True)
                if proc.returncode:
                    failed.append(key)
                del live[gpu]
        free=dict(tuple(map(int,l.split(","))) for l in subprocess.check_output(
            ["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True).splitlines())
        for gpu in args.gpus:
            if gpu in live or free[gpu]<15000 or not pending:
                continue
            key,cmd=pending.popleft()
            with (logs/(key+".log")).open("xb") as log:
                job=subprocess.Popen([sys.executable,"-u","-m",*cmd,"--root",str(args.root),"--gpu",str(gpu)],
                        stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),
                        ROBODOJO_RENDER_GPU=str(gpu)))
            live[gpu]=job,key
        if pending or live:
            time.sleep(8)
    if failed:
        raise RuntimeError(f"worker processes failed: {failed}")


if __name__=="__main__":
    main()
