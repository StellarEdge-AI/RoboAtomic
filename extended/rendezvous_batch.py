"""Run both rendezvous roles and checkpoints against one native scene and cross."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from extended import dual_case, visual_batch, worker
from spatial.native import MARKERS, FRONT_DOTS, annotated_frame, mark_cross, write
from spatial.protocol import MODELS


def endpoint_checker(a, side):
    """Pure FK check with bounded joints. No IK solution is dispatched."""
    hand=a.state()["arms"][side]
    initial=np.asarray(hand["q_rad"])
    joints={j["name"]:j for j in a.robot_model["joints"]}
    chain=[joints[k] for k in hand["joint_names"]]
    def wrist(q):
        t=np.eye(4)
        for j,v in zip(chain,q):
            turn=np.eye(4)
            turn[:3,:3]=Rotation.from_rotvec(np.asarray(j["axis"])*v).as_matrix()
            t=t@j["T_parent_joint"]@turn
        return t
    observed=np.eye(4)
    observed[:3,:3]=Rotation.from_quat(hand["ee_pose"]["quaternion_xyzw"]).as_matrix()
    observed[:3,3]=hand["ee_pose"]["position_m"]
    world=observed@np.linalg.inv(wrist(initial))
    low,high=np.asarray(a.arm_joint_limits[side]).T
    def check(goal):
        def error(q):
            pose=world@wrist(q)
            return pose[:3,3]+.1501*pose[:3,0]-goal
        best=math.inf
        for seed in (initial,(low+high)/2,initial+.12*(high-low)):
            q=least_squares(error,np.clip(seed,low+1e-6,high-1e-6),
                            bounds=(low,high),max_nfev=100).x
            best=min(best,float(np.linalg.norm(error(q))))
            if best<=.004:break
        return best
    return check


def frozen_target(a, scene, layout):
    errors=[]
    table=scene.table(errors)
    objects=scene.objects(errors)
    if errors or not objects or not table or table["top_z_m"] is None:
        raise ValueError(f"unbound native scene geometry: {errors}")
    obstacles=[(np.asarray(o["position_m"]),Rotation.from_quat(o["quaternion_xyzw"]).inv(),
                np.asarray(o["bbox_local_min_m"]),np.asarray(o["bbox_local_max_m"])) for o in objects]
    def gap(point):
        return min(np.linalg.norm(np.maximum(np.maximum(lo-inv.apply(point-pos),inv.apply(point-pos)-hi),0.))
                   for pos,inv,lo,hi in obstacles)
    centers,width=dual_case._hands(a)
    if min(width.values())<dual_case.OPEN_M or centers["right"][0]-centers["left"][0]<.32:
        raise ValueError("invalid open-hand start")
    mid_x=float((centers["left"][0]+centers["right"][0])/2)
    angle=math.tau*layout/8
    near=(mid_x+.025*math.cos(angle),-.12+.025*math.sin(angle))
    candidates=[(near[0]+dx,near[1]+dy) for dx,dy in (
        (0.,0.),(0.,-.045),(0.,.045),(.045,0.),(-.045,0.),(.045,-.05),(-.045,-.05),
        (.045,.05),(-.045,.05),(0.,-.09))]
    # Fallback patches stay central and are enumerated independently of model
    # and receiver identity, in order of distance from the preferred patch.
    grid=[(mid_x+dx,dy) for dx in (-.09,-.06,-.03,0.,.03,.06,.09)
          for dy in (-.22,-.19,-.16,-.13,-.10,-.07,-.04,0.)]
    candidates.extend(sorted(grid,key=lambda xy:(math.dist(near,xy),xy)))
    check={side:endpoint_checker(a,side) for side in dual_case.SIDES}
    for index,(x,y) in enumerate(candidates):
        cross=np.array([x,y,table["top_z_m"]+.001])
        target=np.array([x,y,table["top_z_m"]+dual_case.HEIGHT_M])
        endpoints={s:target+[sign*dual_case.GAP_M,0.,0.] for s,sign in (("left",-1),("right",1))}
        min_clearance=min(gap(point) for point in (target,*endpoints.values()))
        if gap(cross)<=.032 or min_clearance<.055:
            continue
        if any(np.linalg.norm(centers[s]-p)<=dual_case.MIN_PROGRESS_M+dual_case.RECEIVER_TOL_M+dual_case.RELATIVE_TOL_M
               for s in dual_case.SIDES for p in (target,endpoints[s])):
            continue
        residual={s:{role:check[s](p) for role,p in (("receiver",target),("follower",endpoints[s]))}
                  for s in dual_case.SIDES}
        if max(max(r.values()) for r in residual.values())>.004:
            continue
        mark_cross(cross)
        imgs,_,_,pixels=annotated_frame(a)
        if pixels>=8:
            return target,cross,imgs,dict(candidate_index=index,tip_fk_residual_m=residual,
                    min_obstacle_clearance_m=float(min_clearance),reference_marker_pixels=pixels)
    raise ValueError("no visible shared cross with clear and reachable endpoints for both role assignments")


@contextmanager
def audit_policy_camera(reference, record):
    """Inspect the first marked camera input before action prediction; return it unchanged."""
    original=worker.annotated_frame
    def observe(a):
        frame=original(a)
        if "original_rgb" not in record:
            imgs,_,_,pixels=frame
            if pixels<8:raise ValueError("cross missing in the first policy frame")
            info=record["fixed_rendezvous_scene"]
            info["marker_pixels"]=pixels
            visual_batch.inspect_rgb(reference,imgs,info)
            record["original_rgb"]={c:worker.digest(im.tobytes()) for c,im in imgs.items()}
            record["status"]="execution_error"
        return frame
    worker.annotated_frame=observe
    try:
        yield
    finally:
        worker.annotated_frame=original


def run(args):
    from dojo_bench.sim_runtime.robodojo_adapter import RoboDojoAdapter
    from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder
    paths=[Path(m.__file__) for m in (dual_case,visual_batch,worker)]+[Path(__file__)]
    code=worker.digest(b"".join(p.read_bytes() for p in sorted(paths,key=lambda p:p.name)))
    urls={} if args.capture_only else json.loads((args.root/"urls.json").read_bytes())
    cases=[(v,m,f"dual--{v}--{args.layout}--{m}") for v in dual_case.VARIANTS
           for m in (list(urls) if args.layout%2==0 else list(reversed(urls)))]
    args.out.mkdir(exist_ok=True,parents=True)
    if any((args.out/key/"result.json").exists() for _,_,key in cases) and not args.capture_only:
        raise ValueError("use a fresh output lane for a new scene cohort")
    a=RoboDojoAdapter(SimpleNamespace(run_dir=str(args.out/f"native-dual-{args.layout}"),task=dual_case.TASK,
                layout_id=args.layout,seed=0,gpu=args.gpu,observation_profile="rgb_proprio_calibrated_v1",
                robodojo_root=os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")))
    try:
        MARKERS.clear()
        FRONT_DOTS.clear()
        a.goals={"left":1.,"right":1.}
        a.native_actions_dispatched=0
        if a.env.current_env_seed_map.get(0)!=args.layout:
            raise ValueError("unexpected layout")
        a.env.step_lim=1600
        def local_end():
            if not a.env.success[0] or not a._native_validity()["valid"] or a.env.take_action_cnt[0]>=1600:
                a.env.end_flag[0]=True
            return bool(a.env.end_flag[0])
        a.env.is_episode_end=local_end
        snapshot=visual_batch.Snapshot(a)
        physical=snapshot.restore()
        scene=SceneTruthRecorder(a.env,args.out/f"geometry-{args.layout}.jsonl")
        target,cross,refs,geometry=frozen_target(a,scene,args.layout)
        reference={cam:visual_batch.thumb(im) for cam,im in refs.items()}
        meta=dict(version=1,scene_id=snapshot.id,snapshot_sha256=snapshot.sha,source_sha256=code,
                  target_world_m=target.tolist(),cross_world_m=cross.tolist(),gap_m=dual_case.GAP_M,
                  warmup_physics=visual_batch.PHYSICS_SETTLE,warmup_render=visual_batch.RENDER_SETTLE,
                  reference_rgb={c:worker.digest(img.tobytes()) for c,img in refs.items()},**geometry)
        write(args.out/f"fixed-scene-{args.layout}.json",dict(**meta,physics=physical,
               reference_thumbnails={c:visual_batch.png64(v) for c,v in reference.items()}))
        probe={}
        for variant,model,key in cases:
            folder=args.out/key
            info=dict(meta)
            record=dict(family="dual",variant=variant,layout=args.layout,model=model,task=dual_case.TASK,
                source_sha256=code,status="preparation_error",frames=[],forwards=[],changes=[],fixed_rendezvous_scene=info)
            try:
                info["physics_max_delta"]=visual_batch.check_restore(physical,snapshot.restore())
                MARKERS.clear()
                mark_cross(cross)
                start,width=dual_case._hands(a)
                if min(width.values())<dual_case.OPEN_M or start["right"][0]-start["left"][0]<.32:
                    raise ValueError("closed or displaced grippers after reset")
                case=dual_case.Rendezvous(a,variant.split("_")[0],start,target)
                if args.capture_only:
                    with audit_policy_camera(reference,record):
                        worker.annotated_frame(a)
                    probe[key]=dict(pair_pose=case.observe(0)["pair_pose"],raw_thumbnail_mae=info["raw_thumbnail_mae"],
                                    physics_max_delta=info["physics_max_delta"],marker_pixels=info["marker_pixels"])
                    continue
                folder.mkdir(exist_ok=True)
                record["stages"]=list(case.stages)
                with audit_policy_camera(reference,record):
                    worker.run_policy(a,case,dual_case,"dual",variant,model,urls[model],folder,record)
                record["status"]="scored"
            except Exception as exc:
                if args.capture_only:raise
                folder.mkdir(exist_ok=True)
                record.update(error=repr(exc),traceback=traceback.format_exc())
            write(folder/"result.json",record)
            print("EXT_RESULT",key,record["status"],record.get("steps"),record.get("error",""),flush=True)
        if args.capture_only:
            write(args.out/f"capture-only-{args.layout}.json",dict(**meta,restored_branches=probe))
            print("FIXED_RENDEZVOUS_CANARY",args.layout,target.tolist(),geometry,flush=True)
    finally:
        a.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layout",type=int,choices=range(8),required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--capture-only",action="store_true")
    run(p.parse_args())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
