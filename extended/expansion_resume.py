"""Resume a partially completed expansion queue using its immutable per-cohort logs."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from extended.expansion_queue import launch


LANES = {"runs":("src","schedule"), "runs-settled":("src-settled","recovery"),
         "runs-exact":("src-exact","exact")}


def log_line(root,lane,*parts):
    with (root/(LANES[lane][1]+".log")).open("a",encoding="utf-8") as log:
        print(*parts,file=log,flush=True)


def active_workers(root):
    live={}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            argv=(proc/"cmdline").read_bytes().decode().split("\0")
        except (OSError,UnicodeDecodeError):
            continue
        if "extended.expansion_batch" not in argv or str(root) not in argv:
            continue
        fields={key:argv[argv.index("--"+key)+1] for key in ("gpu","family","task","layout","lane")}
        live[int(proc.name)]=(int(fields["gpu"]),fields["lane"],(fields["family"],fields["task"],int(fields["layout"])))
    return live


def prep_only(records):
    return all(d["status"]=="preparation_error" and not d["forwards"] and not d.get("partial_video_sha256")
               and not d.get("video_sha256") and all(f["step"]==0 for f in d["frames"])
               and any(x in d.get("error","") for x in ("restore mismatch:","raw observation does not match shared scene:",
                                                         "UnStableError","native stability")) for d in records)


def classify(root,key,specs,cache):
    for lane in LANES:
        locs=[root/lane/(s["id"]+"--"+m)/"result.json" for s in specs for m in ("vla50k","vla100k")]
        if not all(p.exists() for p in locs):
            return lane
        if (lane,key) not in cache:
            cache[lane,key]=prep_only([json.loads(p.read_bytes()) for p in locs])
        if not cache[lane,key]:
            break
    return None


def main(root):
    specs={}
    for p in sorted(root.glob("plan-*.json")):
        for row in json.loads(p.read_bytes()):
            specs.setdefault((row["family"],row["task"],row["layout"]),[]).append(row)
    if sum(map(len,specs.values()))!=86:
        raise ValueError("incomplete expansion plan")
    owned,cache={},{}
    while True:
        for pid,proc in list(owned.items()):
            if proc.poll() is not None:del owned[pid]
        live=active_workers(root)
        busy={gpu for gpu,_,_ in live.values()}
        pending=[]
        for key,rows in specs.items():
            lane=classify(root,key,rows,cache)
            if lane is None:continue
            if any(k==key for _,_,k in live.values()):continue
            log=root/"logs"/f"{lane}-{key[0]}-{key[1]}-{key[2]}.log"
            if log.exists():
                raise RuntimeError(f"inspect exited worker with incomplete result files: {log}")
            pending.append((lane,key))
        if not (pending or live):
            for lane in LANES:log_line(root,lane,"complete",sum((root/"logs"/f"{lane}-{f}-{t}-{l}.log").exists()
                                                               for f,t,l in specs))
            return
        if pending:
            pending.sort(key=lambda item:(item[1][2],item[0]=="runs",sum(map(ord,item[1][1]))%31,item[1]))
            raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
            free=sorted([tuple(map(int,line.split(","))) for line in raw.splitlines()],key=lambda p:-p[1])
            for gpu,mb in free:
                if not pending:break
                if gpu not in range(1,7) or gpu in busy or mb<(11264 if gpu>=5 else 13000):continue
                lane,key=pending.pop(0)
                proc=launch(root,*key,gpu,lane,LANES[lane][0])
                owned[proc.pid]=proc
                log_line(root,lane,"start",*key,"gpu",gpu,"pid",proc.pid)
                time.sleep(2)
        time.sleep(5)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("root",type=Path)
    main(args.parse_args().root)
