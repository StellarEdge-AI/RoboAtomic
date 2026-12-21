"""Run independent model cases on one native layout. Execute with RoboDojo Python."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

from spatial.metrics import score
from spatial.protocol import design


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--item",required=True)
    p.add_argument("--object",required=True)
    p.add_argument("--layout",required=True,type=int,action="append")
    p.add_argument("--gpu",required=True,type=int)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--prior",action="append",type=Path,default=[])
    p.add_argument("--allow-file",type=Path)
    p.add_argument("--level",action="append")
    p.add_argument("--model-url",action="append",required=True,help="MODEL=ws://host:port")
    args=p.parse_args()
    source_sha256=hashlib.sha256(b"".join((Path(__file__).parent/n).read_bytes()
             for n in ("protocol.py","native.py","fixtures.py","worker.py","metrics.py","geometry.py"))).hexdigest()
    allowed=set(json.loads(args.allow_file.read_bytes())) if args.allow_file else None
    from spatial.native import FRONT_DOTS,MARKERS,point_trial,rollout,verify_marker,write
    from dojo_bench.sim_runtime.robodojo_adapter import RoboDojoAdapter
    from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder
    cases=[c for c in design() if c["item"]==args.item and c["object"]==args.object and
           c["layout"] in args.layout and (not args.level or c["level"] in args.level)]
    if not cases:
        p.error("no cases match")
    if args.item!="3.2":
        from spatial.fixtures import install_contact_reporters
        install_contact_reporters(args.object)
    a=None
    snaps={}
    try:
        for case in cases:
            for model_url in args.model_url:
                model,url=model_url.split("=",1)
                if allowed is not None and model+"/"+case["key"] not in allowed:
                    continue
                folder=args.out/model/case["key"]
                if (folder/"result.json").exists():
                    continue
                previous=[root/model/case["key"]/"result.json" for root in args.prior]
                if any(f.exists() and json.loads(f.read_bytes())["status"]=="scored" for f in previous):
                    continue
                folder.mkdir(parents=True,exist_ok=True)
                record=dict(case=case,model=model,status="invalid_preparation",source_sha256=source_sha256)
                try:
                    if a is None:
                        a=RoboDojoAdapter(argparse.Namespace(run_dir=str(folder/"native"),task=case["task"],
                            layout_id=case["layout"],seed=0,gpu=args.gpu,observation_profile="rgb_proprio_calibrated_v1",
                            robodojo_root=os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")))
                        a.goals={"left":1.0,"right":1.0}
                        a.native_actions_dispatched=0
                        if case["item"]!="3.2":
                            from extended import expansion_exact, visual_batch
                            try: snaps[case["layout"]]=expansion_exact.make_snapshot(a)
                            except ValueError: snaps[case["layout"]]=visual_batch.Snapshot(a,minimum_rigid_bodies=1)
                    elif case["layout"] in snaps:
                        snaps[case["layout"]].restore()
                        a.goals={"left":1.0,"right":1.0}
                        a.native_actions_dispatched=0
                    else:
                        from dojo_bench.sim_runtime.native_env import host_articulation_properties
                        from env.scene_manager.objects.articulation import ArticulationObject
                        with host_articulation_properties(ArticulationObject):
                            a.env.reset(seed=[case["layout"]])
                        a.goals={"left":1.0,"right":1.0}
                        a.native_actions_dispatched=0
                        if case["item"]!="3.2":
                            from extended import expansion_exact, visual_batch
                            try: snaps[case["layout"]]=expansion_exact.make_snapshot(a)
                            except ValueError: snaps[case["layout"]]=visual_batch.Snapshot(a,minimum_rigid_bodies=1)
                    if a.env.current_env_seed_map.get(0)!=case["layout"] or not a._native_validity()["valid"]:
                        raise ValueError("native layout invalid")
                    # This experiment has its own instruction and 64-step horizon.
                    # Native task reward can terminate an unrelated local instruction.
                    a.env.step_lim=1600
                    def local_end():
                        if not a.env.success[0] or not a._native_validity()["valid"] or a.env.take_action_cnt[0]>=1600:
                            a.env.end_flag[0]=True
                        return bool(a.env.end_flag[0])
                    a.env.is_episode_end=local_end
                    MARKERS.clear()
                    FRONT_DOTS.clear()
                    scene=SceneTruthRecorder(a.env,folder/"scene.jsonl")
                    a.spatial_evidence=folder
                    if args.item=="3.2":
                        arm,goal,observe,params=point_trial(a,scene,case)
                    else:
                        from spatial.fixtures import object_trial
                        arm,goal,observe,params=object_trial(a,scene,case)
                    verify_marker(a,folder)
                    record.update(goal=goal,start=observe(0),status="incomplete_execution")
                    frames,trace=rollout(a,case,model,url,arm,observe,folder)
                    write(folder/"trajectory.json",dict(frames=frames,forwards=trace))
                    record.update(status="scored",metrics=score(case["item"],frames,**params),forwards=len(trace))
                except Exception as e:
                    record.update(error=repr(e),traceback=traceback.format_exc())
                write(folder/"result.json",record)
                print("SPATIAL_RESULT",case["key"],model,record["status"],record.get("error",""),flush=True)
                if a is None:
                    raise RuntimeError("native bootstrap failed; worker cannot reuse the application")
    finally:
        if a is not None:
            a.close(progress=lambda ev:print("SPATIAL_CLOSE",ev,flush=True))


if __name__=="__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
