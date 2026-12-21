"""Schedule distinct settings in isolated native workers with bounded GPU usage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from spatial.protocol import MODELS,design


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--job",action="append",required=True,help="ITEM/OBJECT/LAYOUT or ITEM/OBJECT/all")
    parser.add_argument("--model-url",action="append",required=True)
    parser.add_argument("--native-python",required=True)
    parser.add_argument("--repair-preparation",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    for spec in args.job:
        item,obj,layout=spec.split("/")
        for idx in range(8) if layout=="all" else [int(layout)]:
            cases=[c for c in design() if (c["item"],c["object"],c["layout"])==(item,obj,idx)]
            if not cases:
                raise ValueError("unknown spatial setting "+spec)
            roots=[p for p in args.root.iterdir() if (p/"controller.log").is_file()]
            selected=[]
            for c in cases:
                for m in MODELS:
                    key=m+"/"+c["key"]
                    statuses=[]
                    for root in roots:
                        f=root/key/"result.json"
                        if not f.exists():continue
                        status=json.loads(f.read_bytes())["status"]
                        faults=root/"render-faults.json"
                        if faults.exists():
                            cutoff=json.loads(faults.read_bytes()).get(item+"/"+obj)
                            if cutoff and f.stat().st_mtime>=cutoff:status="technical_error"
                        statuses.append(status)
                    if not statuses or all(s=="technical_error" or (args.repair_preparation and s=="invalid_preparation")
                                           for s in statuses):
                        selected.append(key)
            if not selected:
                continue
            name=f"{item}-{obj}-{idx}"
            manifest=args.out/(name+"-selected.json")
            if manifest.exists():
                continue
            manifest.write_text(json.dumps(selected))
            available=lambda:int(subprocess.check_output(["nvidia-smi","-i",str(args.gpu),
                "--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
            while available()<15000:
                time.sleep(20)
            argv=[args.native_python,"-m","spatial.worker","--item",item,"--object",obj,"--layout",str(idx),
                  "--gpu",str(args.gpu),"--out",str(args.out),"--allow-file",str(manifest)]
            for url in args.model_url:
                argv+=["--model-url",url]
            remaining=selected.copy()
            for part in range(len(selected)):
                previous_count=len(remaining)
                log=args.out/(name+("-part"+str(part) if part else "")+".log")
                print("START",name,len(selected),flush=True)
                with log.open("xb") as output,log.open("rb") as inspect:
                    proc=subprocess.Popen(argv,stdout=output,stderr=subprocess.STDOUT)
                    start=time.monotonic()
                    while proc.poll() is None:
                        buf=inspect.read(1<<20)
                        if b"ERROR_OUT_OF_DEVICE_MEMORY" in buf or time.monotonic()-start>1200:
                            proc.terminate()
                            try: proc.wait(timeout=15)
                            except subprocess.TimeoutExpired: proc.kill()
                            break
                        time.sleep(3)
                    result=proc.wait()
                print("FINISH",name,result,flush=True)
                remaining=[key for key in remaining if not (args.out/key/"result.json").exists()]
                if not remaining or len(remaining)==previous_count:
                    break


if __name__=="__main__":
    main()
