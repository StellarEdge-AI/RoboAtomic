"""Run one cohort of new cases on a shared, restored native task layout."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

from extended import expansion_exact, visual_batch, worker
from spatial.native import FRONT_DOTS, MARKERS, annotated_frame, write
from spatial.protocol import MODELS


def catalog(family):
    module = importlib.import_module("extended.expansion_" + family)
    return module, module.CASES


def source_id(module):
    sources = [Path(m.__file__) for m in (module, visual_batch, worker)]
    sources.extend([Path(__file__), Path(annotated_frame.__code__.co_filename)])
    return hashlib.sha256(b"".join(path.name.encode() + b"\0" + path.read_bytes()
                                  for path in sorted(sources, key=lambda p:p.name))).hexdigest()


def run(args):
    from dojo_bench.sim_runtime.robodojo_adapter import RoboDojoAdapter
    from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder
    from spatial.fixtures import install_contact_reporters

    mod, cases = catalog(args.family)
    specs = [s for s in cases if s["task"] == args.task and s["layout"] == args.layout]
    if not specs:
        raise ValueError("unknown task/layout")
    urls = json.loads((args.root/"urls.json").read_bytes())
    plans = [(s, model) for s in specs for model in (list(urls) if args.layout % 2 == 0 else list(reversed(urls)))]
    out = args.root / args.lane
    out.mkdir(exist_ok=True)
    paths = { (s["id"],model):out / (s["id"]+"--"+model) for s,model in plans }
    if any((p/"result.json").exists() for p in paths.values()):
        raise FileExistsError("a cohort already exists in this output lane")
    if getattr(mod,"CONTACT_KIND",None):
        install_contact_reporters(mod.CONTACT_KIND)
    digest = source_id(mod)
    def new_record(s,model):
        return dict(family=args.family,case_id=s["id"],spec=s,layout=args.layout,task=args.task,
                    variant=s.get("variant",s["id"]),model=model,source_sha256=digest,
                    status="preparation_error",frames=[],forwards=[],changes=[])
    name = f"{args.family}-{args.task}-{args.layout}"
    adapter = None
    try:
        adapter = RoboDojoAdapter(SimpleNamespace(run_dir=str(out/("native-"+name)),task=args.task,
                   layout_id=args.layout,seed=0,gpu=args.gpu,observation_profile="rgb_proprio_calibrated_v1",
                   robodojo_root=os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")))
        a = adapter
        a.goals = {"left":1., "right":1.}
        a.native_actions_dispatched = 0
        if a.env.current_env_seed_map.get(0) != args.layout:
            raise ValueError("wrong native layout seed")
        a.env.step_lim = 1600
        def end():
            if not a.env.success[0] or not a._native_validity()["valid"] or a.env.take_action_cnt[0]>=1600:
                a.env.end_flag[0] = True
            return bool(a.env.end_flag[0])
        a.env.is_episode_end = end
        MARKERS.clear()
        FRONT_DOTS.clear()
        try:
            snap = expansion_exact.make_snapshot(a)
        except ValueError:
            snap = visual_batch.Snapshot(a, minimum_rigid_bodies=1)
        physical = snap.restore()
        reference = {k:visual_batch.thumb(img) for k,img in annotated_frame(a)[0].items()}
        write(out/("snapshot-"+name+".json"),dict(scene_id=snap.id,sha256=snap.sha,physics=physical,
              reference={k:visual_batch.png64(v) for k,v in reference.items()}))
        for spec, model in plans:
            record = new_record(spec,model)
            folder = paths[spec["id"],model]
            folder.mkdir(exist_ok=True)
            try:
                info = dict(scene_id=snap.id,snapshot_sha256=snap.sha)
                record["fixed_scene"] = info
                info["physics_max_delta"] = visual_batch.check_restore(physical,snap.restore())
                MARKERS.clear()
                FRONT_DOTS.clear()
                scene = SceneTruthRecorder(a.env,folder/"scene.jsonl")
                case = mod.prepare(a,scene,spec,folder)
                record["stages"] = list(case.stages)
                def camera(adapter):
                    value = annotated_frame(adapter)
                    if "raw_thumbnails" not in info:
                        visual_batch.inspect_rgb(reference,value[0],info)
                        record["raw_rgb"] = {k:worker.digest(img.tobytes()) for k,img in value[0].items()}
                        record["status"] = "execution_error"
                    return value
                worker.annotated_frame = camera
                worker.run_policy(a,case,mod,args.family,record["variant"],model,urls[model],folder,record)
                res = mod.verify(spec,record)
                if (res["success"],res["completed"]) != (record["success"],record["completed"]):
                    raise ValueError("score replay differs from online stage transitions")
                record["status"] = "scored"
            except Exception as e:
                record.update(error=repr(e),traceback=traceback.format_exc())
                partial = folder/"head.mp4"
                if partial.is_file() and partial.stat().st_size>1000:
                    record["partial_video_sha256"] = worker.digest(partial.read_bytes())
            finally:
                worker.annotated_frame = annotated_frame
            write(folder/"result.json",record)
            print("RESULT",spec["id"],model,record["status"],record.get("steps"),record.get("error",""),flush=True)
    except Exception as e:
        error = traceback.format_exc()
        for s,model in plans:
            folder = paths[s["id"],model]
            if (folder/"result.json").exists():
                continue
            folder.mkdir(exist_ok=True)
            record = new_record(s,model)
            record.update(error=repr(e),traceback=error)
            write(folder/"result.json",record)
        print("BOOTSTRAP",name,repr(e),flush=True)
    finally:
        if adapter is not None:
            adapter.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--family",required=True,choices=["long","visual","dual"])
    parser.add_argument("--task",required=True)
    parser.add_argument("--layout",required=True,type=int)
    parser.add_argument("--gpu",required=True,type=int)
    parser.add_argument("--lane",default="runs")
    run(parser.parse_args())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
