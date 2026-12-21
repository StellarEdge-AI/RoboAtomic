"""Run all spatial settings for one official checkpoint, resuming settled rows."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from spatial.protocol import design


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model-url",required=True)
    p.add_argument("--gpus",type=int,nargs="+",required=True)
    args = p.parse_args()
    model,url = args.model_url.split("=",1)
    args.out.mkdir(parents=True,exist_ok=True)
    groups = {}
    for c in design():
        groups.setdefault((c["item"],c["object"],c["layout"]),[]).append(c["key"])
    pending,live = deque((key,None) for key in groups), {}
    while pending or live:
        for gpu,(job,key,level,log) in list(live.items()):
            if job.poll() is None:
                continue
            log.close()
            print("exit",key,job.returncode,flush=True)
            del live[gpu]
            if level is None:
                for case in groups[key]:
                    if not (args.out/model/case/"result.json").exists():
                        pending.append((key,case.rsplit("--",1)[1]))
        free = dict(tuple(map(int,line.split(","))) for line in subprocess.check_output(
            ["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True).splitlines())
        for gpu in args.gpus:
            if not pending or gpu in live or free[gpu]<15000:
                continue
            key,level = pending.popleft()
            if all((args.out/model/c/"result.json").exists() for c in groups[key]):
                continue
            item,obj,layout = key
            log = (args.out/f"{item}-{obj}-{layout}.log").open("ab")
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ROBODOJO_RENDER_GPU=str(gpu))
            cmd = [sys.executable,"-u","-m","spatial.worker","--gpu",str(gpu),"--item",item,
                   "--object",obj,"--layout",str(layout),"--model-url",args.model_url,"--out",str(args.out)]
            if level is not None:
                cmd.extend(("--level",level))
            try:
                job = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            except BaseException:
                log.close()
                raise
            live[gpu] = job,key,level,log
            print("start",key,gpu,job.pid,flush=True)
        if pending or live:
            time.sleep(6)
    records = [args.out/model/c/"result.json" for keys in groups.values() for c in keys]
    missing = [f.parent.name for f in records if not f.exists()]
    statuses = {f.parent.name: json.loads(f.read_bytes())["status"] for f in records if f.exists()}
    (args.out/"accounting.json").write_text(json.dumps(dict(model=model,statuses=statuses,missing=missing)))
    if missing:
        raise RuntimeError(f"{len(missing)} spatial settings missing a result")


if __name__ == "__main__":
    main()
