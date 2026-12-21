"""Branch six camera-robustness trials from a single loaded, lit RoboDojo scene."""
import argparse
import base64
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import traceback
from types import SimpleNamespace
import uuid

import numpy as np
from PIL import Image

from extended import visual_case, worker
from spatial.native import MARKERS, FRONT_DOTS, annotated_frame, write
from spatial.protocol import MODELS


PHYSICS_SETTLE = 12
RENDER_SETTLE = 48
THUMB_MAE = 8.


def clone(v):
    if callable(v):
        return v
    if isinstance(v, dict):
        return {k:clone(a) for k,a in v.items()}
    if isinstance(v, list):
        return [clone(a) for a in v]
    if isinstance(v, tuple):
        return tuple(clone(a) for a in v)
    if hasattr(v,"clone"):
        return v.clone()
    return deepcopy(v)


def numbers(v):
    if isinstance(v, dict):
        return {str(k):numbers(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):
        return [numbers(x) for x in v]
    if hasattr(v,"detach"):
        v=v.detach().cpu()
    return v.tolist() if hasattr(v,"tolist") else v


def rigid_state(obj):
    position, quaternion = obj.get_world_pose()
    velocity = obj._rigid_prim_view.get_velocities()[0]
    return dict(position=clone(position), quaternion=clone(quaternion),
                linear_velocity=clone(velocity[:3]), angular_velocity=clone(velocity[3:]))


def fields(obj, names):
    return {n:clone(getattr(obj,n)) for n in names if hasattr(obj,n)}


def put_fields(obj, values):
    for key,value in values.items():
        setattr(obj,key,clone(value))


class Snapshot:
    def __init__(self, a, minimum_rigid_bodies=3):
        import torch
        self.a = a
        e = a.env
        if not a._native_validity()["valid"] or e.take_action_cnt != [0] or not e.success[0]:
            raise ValueError("snapshot requires a valid untouched bootstrap")
        self.id = uuid.uuid4().hex
        self.scene = e.sim.scene
        self.physical = clone(self.scene.get_state(is_relative=False))
        if len(set(id(x) for x in a.robot.robot_key)) < 2 or any(
                id(x) not in {id(v) for v in self.scene.articulations.values()} for x in a.robot.robot_key):
            raise ValueError("interactive scene does not own both native arms")
        self.targets = {name:fields(asset.data,["joint_pos_target","joint_vel_target","joint_effort_target"])
                        for name,asset in self.scene.articulations.items()}
        layout = e.scene_manager.layout_manager
        if any(layout.get_layout_records(0,k) for k in ("Articulation","Garment")):
            raise ValueError("snapshot does not cover articulated or deformable task objects")
        self.bodies = {r["inst_name"]:layout.get_scene_object(0,r["inst_name"])
                       for r in layout.get_layout_records(0,"Rigid")}
        if len(self.bodies)<minimum_rigid_bodies:
            raise ValueError("scene lacks the required measured rigid bodies")
        self.rigid = {name:rigid_state(obj) for name,obj in self.bodies.items()}
        self.previous = clone(a.robot.control_manager.prev_control)
        if not all(q.is_empty() for q in a.robot.control_manager.control_queue):
            raise ValueError("snapshot has pending controls")
        self.evaluator = fields(e,["success","end_flag","take_action_cnt","episode_nums","support_arm_action"])
        self.counters = fields(e.sim,["common_step_counter","_sim_step_counter","episode_length_buf"])
        self.adapter = fields(a,["goals","last_dispatched_goals","native_actions_dispatched","control_step",
                                 "evaluator_actions","last_ee_ik"])
        self.reward = {k:clone(v) for k,v in vars(e.reward_manager).items() if k not in ("env","func_parser")}
        self.parser = fields(e.reward_manager.func_parser,["pre_state","robot_origin_endpose","joint_ratio_transition_state"])
        self.rng = (random.getstate(),np.random.get_state(),torch.random.get_rng_state(),torch.cuda.get_rng_state())
        raw=json.dumps(numbers(dict(physics=self.physical,rigid=self.rigid,targets=self.targets,command=self.previous)),
                       allow_nan=False,sort_keys=True,separators=(",",":")).encode()
        self.sha = hashlib.sha256(raw).hexdigest()

    def restore(self):
        import torch
        a=self.a
        if not a._native_validity()["valid"]:
            raise ValueError("native instability recorded since snapshot")
        e=a.env
        # reset() here is IsaacLab InteractiveScene.reset: it clears asset
        # actuator/sensor buffers. EvalEnv.reset would reload lights and textures.
        self.scene.reset()
        self.scene.reset_to(self.physical,is_relative=False)
        for name,asset in self.scene.articulations.items():
            t=self.targets[name]
            asset.set_joint_position_target(t["joint_pos_target"])
            asset.set_joint_velocity_target(t["joint_vel_target"])
            asset.set_joint_effort_target(t["joint_effort_target"])
        for name,obj in self.bodies.items():
            s=self.rigid[name]
            obj.set_world_pose(position=s["position"],orientation=s["quaternion"])
            obj.set_linear_velocity(s["linear_velocity"])
            obj.set_angular_velocity(s["angular_velocity"])
        self.scene.write_data_to_sim()
        a.robot.control_manager.reset()
        a.robot.control_manager.prev_control=clone(self.previous)
        put_fields(e,self.evaluator)
        put_fields(e.sim,self.counters)
        put_fields(a,self.adapter)
        put_fields(e.reward_manager,self.reward)
        put_fields(e.reward_manager.func_parser,self.parser)
        random.setstate(self.rng[0])
        np.random.set_state(self.rng[1])
        torch.random.set_rng_state(self.rng[2])
        torch.cuda.set_rng_state(self.rng[3])
        for _ in range(PHYSICS_SETTLE):
            e.sim_step(render=False)
        for _ in range(RENDER_SETTLE):
            e.render()
        if not a._native_validity()["valid"] or e.take_action_cnt != [0]:
            raise ValueError("invalid physics restore or model actions spent during warmup")
        return numbers(dict(
            rigid={n:rigid_state(v) for n,v in self.bodies.items()},
            arms={n:fields(v.data,["joint_pos","joint_vel","joint_pos_target","joint_vel_target","joint_effort_target"])
                  for n,v in self.scene.articulations.items()}))


def check_restore(reference, actual):
    stats={}
    def measured(label, value, limit):
        value=float(value)
        if not np.isfinite(value) or value>limit:
            raise ValueError(f"restore mismatch: {label}={value:.6g}, bound={limit}")
        stats[label]=max(value,stats.get(label,0.))
    for k in ("arms","rigid"):
        if set(reference[k])!=set(actual[k]):
            raise ValueError("changed native entity inventory")
    for name,arm in actual["arms"].items():
        for field,limit in (("joint_pos",.005),("joint_vel",.05),("joint_pos_target",1e-6),
                            ("joint_vel_target",1e-6),("joint_effort_target",1e-6)):
            measured(field,np.max(np.abs(np.asarray(arm[field])-reference["arms"][name][field])),limit)
    for name,body in actual["rigid"].items():
        ref=reference["rigid"][name]
        for field,max_delta in (("position",.004),("linear_velocity",.02),("angular_velocity",.1)):
            measured(field,np.linalg.norm(np.asarray(body[field])-ref[field]),max_delta)
        a,b=np.asarray(body["quaternion"]),np.asarray(ref["quaternion"])
        angle=np.rad2deg(2*np.arccos(np.clip(abs(np.dot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)),0.,1.)))
        measured("angle_deg",angle,3.)
    return stats


def thumb(img):
    return np.array(Image.fromarray(img).resize((80,60),Image.Resampling.BOX))


def png64(img):
    f=io.BytesIO()
    Image.fromarray(img).save(f,format="PNG")
    return base64.b64encode(f.getvalue()).decode("ascii")


def inspect_rgb(reference,imgs,info):
    actual={k:thumb(v) for k,v in imgs.items()}
    err={k:float(np.abs(reference[k].astype(float)-v).mean()) for k,v in actual.items()}
    info["raw_thumbnails"]={k:png64(v) for k,v in actual.items()}
    info["raw_thumbnail_mae"]=err
    if max(err.values())>THUMB_MAE:
        raise ValueError(f"raw observation does not match shared scene: {err}")


def run(args):
    from dojo_bench.sim_runtime.robodojo_adapter import RoboDojoAdapter
    from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder
    source=[Path(__file__),Path(worker.__file__),Path(visual_case.__file__)]
    code=worker.digest(b"".join(f.read_bytes() for f in sorted(source,key=lambda p:p.name)))
    urls={} if args.capture_only else json.loads((args.root/"urls.json").read_bytes())
    plans=[(v,m,f"visual--{v}--{args.layout}--{m}") for v in visual_case.VARIANTS
           for m in (list(urls) if args.layout%2==0 else list(reversed(urls)))]
    args.out.mkdir(exist_ok=True,parents=True)
    if any((args.out/key/"result.json").exists() for _,_,key in plans) and not args.capture_only:
        raise ValueError("use a fresh destination for a new physical scene cohort")
    a=RoboDojoAdapter(SimpleNamespace(run_dir=str(args.out/f"native-visual-{args.layout}"),task=visual_case.TASK,
                      layout_id=args.layout,seed=0,gpu=args.gpu,observation_profile="rgb_proprio_calibrated_v1",
                      robodojo_root=os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")))
    try:
        MARKERS.clear()
        FRONT_DOTS.clear()
        a.goals={"left":1.,"right":1.}
        a.native_actions_dispatched=0
        if a.env.current_env_seed_map.get(0)!=args.layout:
            raise ValueError("unexpected bootstrap layout")
        a.env.step_lim=1600
        def local_end():
            if not a.env.success[0] or not a._native_validity()["valid"] or a.env.take_action_cnt[0]>=1600:
                a.env.end_flag[0]=True
            return bool(a.env.end_flag[0])
        a.env.is_episode_end=local_end
        snapshot=Snapshot(a)
        physical=snapshot.restore()
        ref_imgs=annotated_frame(a)[0]
        reference={k:thumb(v) for k,v in ref_imgs.items()}
        meta=dict(version=1,scene_id=snapshot.id,snapshot_sha256=snapshot.sha,source_sha256=code,
                  warmup_physics=PHYSICS_SETTLE,warmup_render=RENDER_SETTLE,
                  reference_rgb={k:worker.digest(v.tobytes()) for k,v in ref_imgs.items()})
        write(args.out/f"fixed-scene-{args.layout}.json",dict(**meta,physics=physical,
                    reference_thumbnails={k:png64(v) for k,v in reference.items()}))
        if args.capture_only:
            # Exercise a nontrivial restore in the isolated probe. Neither the
            # mutation nor this native scene is reused by a benchmark rollout.
            obj=next(iter(snapshot.bodies.values()))
            position,quat=obj.get_world_pose()
            new=clone(position)
            new[0]+=.015
            obj.set_world_pose(position=new,orientation=quat)
            asset=next(iter(a.robot.robot_key))
            joint=asset.data.joint_pos.clone()
            joint[:,0]+=.02
            asset.write_joint_state_to_sim(joint,asset.data.joint_vel.clone())
            check=dict(**meta)
            check["physics_max_delta"]=check_restore(physical,snapshot.restore())
            inspect_rgb(reference,annotated_frame(a)[0],check)
            write(args.out/f"capture-only-{args.layout}.json",check)
            print("FIXED_VISUAL_CANARY",args.layout,check["physics_max_delta"],check["raw_thumbnail_mae"],flush=True)
            return
        for variant,model,key in plans:
            folder=args.out/key
            folder.mkdir(exist_ok=True)
            info=dict(meta)
            record=dict(family="visual",variant=variant,layout=args.layout,model=model,task=visual_case.TASK,
                        source_sha256=code,status="preparation_error",frames=[],forwards=[],changes=[],fixed_visual_scene=info)
            try:
                info["physics_max_delta"]=check_restore(physical,snapshot.restore())
                scene=SceneTruthRecorder(a.env,folder/"scene.jsonl")
                case=visual_case.prepare(a,scene,args.layout,variant,folder)
                def transform(imgs,v):
                    if "raw_thumbnails" not in info:
                        inspect_rgb(reference,imgs,info)
                        record["status"]="execution_error"
                    return visual_case.transform(imgs,v)
                module=SimpleNamespace(HORIZON=visual_case.HORIZON,transform=transform)
                record["stages"]=list(case.stages)
                worker.run_policy(a,case,module,"visual",variant,model,urls[model],folder,record)
                record["status"]="scored"
            except Exception as exc:
                record.update(error=repr(exc),traceback=traceback.format_exc())
            write(folder/"result.json",record)
            print("EXT_RESULT",key,record["status"],record.get("steps"),record.get("error",""),flush=True)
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
