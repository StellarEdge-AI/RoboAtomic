"""Schedule distinct shared-scene cohorts. Plans may arrive while workers run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def launch(root, family, task, layout, gpu, lane, src):
    log = root/"logs"/f"{lane}-{family}-{task}-{layout}.log"
    sim_py = os.environ.get("DOJO_BENCH_ROBODOJO_PY", sys.executable)
    sim_bin = str(Path(sim_py).parent)
    rd_root = os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ROBODOJO_RENDER_GPU=str(gpu),
               ACCEPT_EULA="Y",OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
               PYTHONPATH=f"{root/src}:{rd_root}:{rd_root}/XPolicyLab",
               PATH=f"{sim_bin}:{os.environ['PATH']}")
    cmd = [sim_py,"-u","-m","extended.expansion_batch",
           "--root",str(root),"--family",family,"--task",task,"--layout",str(layout),
           "--gpu",str(gpu),"--lane",lane]
    with log.open("xb") as output:
        return subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                                env=env,cwd=rd_root,start_new_session=True)


def schedule(root, lane, src):
    (root/"logs").mkdir(exist_ok=True)
    pending, seen, live = [], set(), {}
    while True:
        for gpu,(process,key) in list(live.items()):
            if process.poll() is not None:
                print("exit",key,process.returncode,flush=True)
                del live[gpu]
        prefix = "plan-" if lane=="runs" else lane+"-plan-"
        plans = sorted(root.glob(prefix+"*.json"))
        for plan in plans:
            for row in json.loads(plan.read_bytes()):
                key = (row["family"], row["task"], row["layout"])
                if key not in seen:
                    seen.add(key)
                    pending.append(key)
        if len(plans)==(3 if lane=="runs" else 1) and not (pending or live):
            print("complete",len(seen),flush=True)
            return
        if pending:
            output = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
            free = sorted([tuple(map(int,l.split(","))) for l in output.splitlines()], key=lambda p:-p[1])
            for gpu,mb in free:
                if not pending:break
                if gpu not in range(1,7) or gpu in live or mb < 13000:continue
                key = pending.pop(0)
                process = launch(root,*key,gpu,lane,src)
                live[gpu] = (process,key)
                print("start",*key,"gpu",gpu,"pid",process.pid,flush=True)
                time.sleep(2)
        time.sleep(5)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--src",default="src")
    p.add_argument("--lane",default="runs")
    args=p.parse_args()
    schedule(args.root,args.lane,args.src)
