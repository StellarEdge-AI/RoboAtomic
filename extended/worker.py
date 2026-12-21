"""Run paired checkpoint rollouts and record the exact head observation at every policy step."""
import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
from spatial.native import FRONT_DOTS, MARKERS, annotated_frame, verify_marker, write
from spatial.protocol import MODELS


def digest(data):
    return sha256(data).hexdigest()


def run_policy(a, case, module, family, variant, model, url, folder, record):
    from dojo_bench.sim_runtime.ws_client import XPolicyLabClient, validate_actions
    from spatial.official_policy import OFFICIAL
    frames, forwards, changes = record["frames"], record["forwards"], record["changes"]
    cap = getattr(module,"HORIZON",192 if family == "long" else 64)
    heads, anchors = {}, []
    policy = XPolicyLabClient(url, evaluation_id="extended-v1", trial_id=folder.name+"-"+model, timeout_s=180)
    encoder = None
    previous_stage = None
    start = last_forward = 0
    try:
        official = OFFICIAL[model](policy,record["task"],policy.trial_id) if model in OFFICIAL else None
        if not official:
            policy.reset()
        for i in range(cap+1):
            f = case.observe(i)
            frames.append(f)
            changed = case.advance(f) if i else False
            if changed:
                changes.append(dict(step=i, stage=int(case.stage)))
                start = i
            imgs, state, _, _ = annotated_frame(a)
            if set(imgs) != {"cam_head","cam_left_wrist","cam_right_wrist"}:
                raise ValueError("unexpected camera set: "+str(list(imgs)))
            if any(im.ndim!=3 or im.shape[2]!=3 or im.dtype!=np.uint8 or np.ptp(im)<12 for im in imgs.values()):
                raise ValueError("invalid native RGB")
            if family == "visual":
                if i == 0:
                    record["original_rgb"] = {k:digest(v.tobytes()) for k,v in imgs.items()}
                imgs = module.transform(imgs,variant)
            head = np.ascontiguousarray(imgs["cam_head"])
            if encoder is None:
                h,w = head.shape[:2]
                cmd = ["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                       "-s",f"{w}x{h}","-r","8","-i","pipe:0","-an","-c:v","libx264","-threads","1",
                       "-preset","veryfast","-crf","24","-pix_fmt","yuv420p","-movflags","+faststart",str(folder/"head.mp4")]
                encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            encoder.stdin.write(head.tobytes())
            if case.done or i == cap or (family=="long" and i-start>=64):
                record.update(steps=i, success=bool(case.done), completed=int(case.stage),
                              stop="success" if case.done else ("stage_budget" if i-start>=64 and family=="long" else "horizon"))
                break
            heads[i] = head.copy()
            if official:
                official.observe(i, imgs, state, case.prompt())
            if i == 0 or changed or i-last_forward >= (official.replan if official else 24):
                block = case.prompt()
                if len(block.splitlines())!=3:
                    raise ValueError("incomplete hierarchical instruction")
                stage = case.stage
                recent = [dict(sim_frame=j,face_view=heads[j]) for j in range(i-4*min(15,i//4),i,4)]
                obs = dict(vision=imgs, state=state, sim_frame=i, atom_index=stage,
                           atom_memory_v1=dict(version=1,atom_index=previous_stage,recent=recent,
                               atoms=[dict(sim_frame=j,face_view=heads[j]) for j in anchors]),
                           benchmark_task_block=block,benchmark_seed=42+i)
                if official:
                    actions,proof = official.infer(imgs,state,block)
                else:
                    reply = policy.request("infer",{"observation":obs},step=i)["payload"]
                    proof = reply["stellarvla_benchmark"]
                    if proof!=dict(checkpoint=MODELS[model],commit="ca15093",task_block_sha256=digest(block.encode()),seed=42+i):
                        raise ValueError("checkpoint proof mismatch")
                    actions = validate_actions(reply["actions"],minimum=32)
                    if len(actions)!=32:
                        raise ValueError("invalid prediction horizon")
                forwards.append(dict(step=i,stage=stage,prompt=block,proof=proof,actions=actions,
                                     rgb={k:digest(v.tobytes()) for k,v in imgs.items()},
                                     recent=[r["sim_frame"] for r in recent] if not official else None,
                                     anchors=anchors.copy() if not official else None))
                if previous_stage!=stage:
                    anchors.append(i)
                last_forward=i
                previous_stage=stage
            if not a._native_ee_action(actions[i-last_forward]):
                raise ValueError(f"native termination at step {i}")
        encoder.stdin.close()
        if encoder.wait(timeout=45):
            raise ValueError("encoder failed")
        path=folder/"head.mp4"
        probe=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
                                       "stream=nb_frames,codec_name","-of","json",str(path)])
        stream=json.loads(probe)["streams"][0]
        if stream["codec_name"]!="h264" or int(stream["nb_frames"])!=len(frames):
            raise ValueError("camera recording incomplete")
        record["video_sha256"]=digest(path.read_bytes())
    finally:
        try:
            if encoder is not None and encoder.poll() is None:
                # Flush observations already written when a native episode stops early.
                try:
                    if not encoder.stdin.closed:
                        encoder.stdin.close()
                    encoder.wait(timeout=45)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    encoder.kill()
                    encoder.wait()
        finally:
            policy.close()


def main():
    from dojo_bench.sim_runtime.robodojo_adapter import RoboDojoAdapter
    from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder
    from dojo_bench.sim_runtime.native_env import host_articulation_properties
    p=argparse.ArgumentParser()
    p.add_argument("--family",choices=["long","visual","dual"],required=True)
    p.add_argument("--module",choices=["pickup","transfer"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layout",type=int,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--only",nargs="*",default=None)
    p.add_argument("--fresh-only",action="store_true",
                   help="Run one case on the already validated native bootstrap layout, without a second reset.")
    args=p.parse_args()
    if args.fresh_only and (not args.only or len(args.only)!=1):
        p.error("--fresh-only requires exactly one --only case")
    if args.module and (args.module,args.family) not in (("pickup","long"),("transfer","dual")):
        p.error("invalid task module for this family")
    module=importlib.import_module("extended."+(args.module or args.family)+"_case")
    env=args.root
    urls=json.loads((env/"urls.json").read_bytes())
    if hasattr(module,"CONTACT_KIND"):
        from spatial.fixtures import install_contact_reporters
        module_kind=module.CONTACT_KIND
        install_contact_reporters(module_kind)
    codehash=digest(b"".join(f.read_bytes() for f in sorted((Path(__file__),Path(module.__file__)))))
    a=None
    try:
        for variant in module.VARIANTS:
            for model in (list(urls) if args.layout%2==0 else list(reversed(urls))):
                label=f"{args.family}--{variant}--{args.layout}--{model}"
                if args.only is not None and label not in args.only:continue
                folder=args.out/label
                if (folder/"result.json").exists():continue
                folder.mkdir(parents=True,exist_ok=True)
                record=dict(family=args.family,variant=variant,layout=args.layout,model=model,task=module.TASK,
                            source_sha256=codehash,status="preparation_error",frames=[],forwards=[],changes=[])
                try:
                    if a is None:
                        a=RoboDojoAdapter(argparse.Namespace(run_dir=str(folder/"native"),task=module.TASK,
                            layout_id=args.layout,seed=0,gpu=args.gpu,observation_profile="rgb_proprio_calibrated_v1",
                            robodojo_root=os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")))
                    from env.scene_manager.objects.articulation import ArticulationObject
                    if not args.fresh_only:
                        with host_articulation_properties(ArticulationObject):
                            a.env.reset(seed=[args.layout])
                    a.goals={"left":1.0,"right":1.0}
                    a.native_actions_dispatched=0
                    if a.env.current_env_seed_map.get(0)!=args.layout or not a._native_validity()["valid"]:
                        raise ValueError("invalid native layout")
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
                    case=module.prepare(a,scene,args.layout,variant,folder)
                    verify_marker(a,folder)
                    record.update(status="execution_error",stages=list(case.stages))
                    run_policy(a,case,module,args.family,variant,model,urls[model],folder,record)
                    record["status"]="scored"
                except Exception as e:
                    record.update(error=repr(e),traceback=traceback.format_exc())
                write(folder/"result.json",record)
                print("EXT_RESULT",label,record["status"],record.get("steps"),record.get("error",""),flush=True)
                if a is None:raise RuntimeError("bootstrap failed")
    finally:
        if a is not None:a.close()


if __name__=="__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

