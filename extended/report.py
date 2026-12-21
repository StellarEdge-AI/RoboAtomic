"""Rebuild the three-dimension comparison from native evidence and camera recordings."""
import argparse
import ast
import base64
from collections import Counter, defaultdict, deque
from hashlib import sha256
from io import BytesIO
import itertools
import json
import math
from pathlib import Path
import re
import shutil
from statistics import median

import av
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from extended import dual_case, long_case, pickup_case, transfer_case, visual_case
from spatial.protocol import MODELS


MODULES = {"long": long_case, "visual": visual_case, "dual": dual_case}
SCENARIOS = {**{v:module for module in MODULES.values() for v in module.VARIANTS},
             "bowl_pickup":pickup_case, "block_handoff":transfer_case}
FAMILY_VARIANTS = {"long": [*long_case.VARIANTS,*pickup_case.VARIANTS],
                   "visual":visual_case.VARIANTS, "dual":[*dual_case.VARIANTS,*transfer_case.VARIANTS]}
LABELS = {"held_block": "持块放置与撤手", "control": "原始画面", "exposure_low": "降低 1 EV",
          "warm_white_balance": "暖白平衡", "left_receiver": "左臂接收", "right_receiver": "右臂接收",
          "bowl_pickup":"从原生起点抓碗并提起", "block_handoff":"持方块进行双臂交接"}
STAGES = {"transport": "搬运到目标上方", "lower": "下放并对齐", "release": "松手放稳", "withdraw": "撤手",
          "approach":"接近碗沿", "grasp":"抓住碗沿", "lift":"提碗离桌"}
CAMERAS = {"cam_head", "cam_left_wrist", "cam_right_wrist"}
THUMB_SIZE = (80,60)
MAX_THUMB_MAE = 8.0


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(a, b):
    return np.allclose(a, b, atol=1e-6, rtol=1e-9)


def sha(data):
    return sha256(data).hexdigest()


def verify_digests(values):
    check(set(values) == CAMERAS and all(re.fullmatch("[0-9a-f]{64}", h) for h in values.values()),
          "incomplete observation hashes")


def verified_action_sequence(record, prompts, events):
    steps = record["steps"]
    changes = {e["step"]: e["stage"] for e in events}
    expected_steps, anchors = [], []
    phase = 0
    last = None
    for step in range(steps):
        if step in changes:
            phase = changes[step]
        if last is None or step in changes or step-last == 24:
            expected_steps.append((step, phase, list(anchors)))
            if step == 0 or step in changes:
                anchors.append(step)
            last = step
    forwards = record["forwards"]
    check(len(forwards) == len(expected_steps), "unexpected number of checkpoint calls")
    for n, (f, (step, phase, memory)) in enumerate(zip(forwards, expected_steps)):
        prompt = prompts[phase]
        check((f["step"], f["stage"], f["prompt"]) == (step, phase, prompt), "wrong action chunk stage or prompt")
        check(f["proof"] == dict(checkpoint=MODELS[record["model"]], commit="ca15093",
                                 task_block_sha256=sha(prompt.encode()), seed=42+step), "checkpoint proof mismatch")
        check(f["anchors"] == memory and f["recent"] == list(range(step-4*min(15,step//4),step,4)),
              "action history indices mismatch")
        verify_digests(f["rgb"])
        actions = f["actions"]
        check(isinstance(actions, list) and len(actions) == 32, "unexpected checkpoint action horizon")
        for row in actions:
            for side in ("left", "right"):
                for suffix, size in (("_ee_pose", 7), ("_ee_joint_state", 1)):
                    vals = row[side+suffix]
                    check(len(vals) == size and all(math.isfinite(x) for x in vals), "invalid model actions")
        end = forwards[n+1]["step"] if n+1 < len(forwards) else steps
        check(1 <= end-step <= 24 and end-step <= len(actions), "missing dispatched action indices")


def long_outcome(frames):
    first = frames[0]
    arm, target = first["arm"], first["target"]
    check(arm in ("left","right") and first["held"] and not first["supported"]
          and first["xy_mm"] > 15 and first["z_mm"] >= 18, "invalid long-chain handoff")
    replay = long_case.LongCase(arm, lambda i: frames[i].copy())
    prompts, events = [replay.prompt()], []
    last_stage_start = 0
    for i, f in enumerate(frames):
        check(f["arm"] == arm and f["target"] == target, "long target binding changed")
        check(len(f["contacts"]) == 3 and all(isinstance(x, int) and x >= 0 for x in f["contacts"]),
              "invalid contact observation")
        left, right, support = map(bool, f["contacts"])
        check((f["held"], f["detached"], f["supported"]) == (left and right, not (left or right), support),
              "long contact interpretation mismatch")
        check(near(f["pair_pose"], f["target_world_m"]+f["tcp_world_m"]+f["reference_world_m"]),
              "long pair geometry mismatch")
        check(near(np.linalg.norm(f["target_quaternion_xyzw"]), 1), "invalid block orientation")
        measured = replay.observe(i)
        for key in ("stage", "stage_name", "aligned", "lowered", "placed"):
            check(f[key] == measured[key], "long frame mismatch: "+key)
        check(near(measured["xy_mm"], f["xy_mm"]), "long horizontal error mismatch")
        if measured["retract_mm"] is not None:
            check(near(measured["retract_mm"], f["retract_mm"]), "long withdrawal mismatch")
        else:
            check(f["retract_mm"] is None, "premature withdrawal reference")
        if i and replay.advance(measured):
            events.append(dict(step=i, stage=replay.stage))
            last_stage_start = i
            if not replay.done:
                prompts.append(replay.prompt())
        if i < len(frames)-1:
            check(not replay.done and i-last_stage_start < 64, "continued past stage stop")
    step = len(frames)-1
    stop = "success" if replay.done else "stage_budget" if step-last_stage_start >= 64 else "horizon"
    check(replay.done or step-last_stage_start == 64 or step == 192, "long horizon ended early")
    summary = f"完成 {replay.stage} / {len(replay.stages)} 个阶段"
    return dict(success=replay.done, completed=replay.stage, changes=events, prompts=prompts,
                stop=stop, summary=summary, xy_mm=frames[-1]["xy_mm"])


def visual_outcome(frames, record):
    first = frames[0]
    check(len(frames)==65 and len(first["bowl_ids"]) == 3 and first["left_aperture_mm"] >= 65,
          "incomplete visual handoff")
    # Three stable scene labels follow the two gripper positions in pair_pose.
    ids = [row[0] for row in first["bowl_ids"]]
    check(ids == sorted(set(ids)), "ambiguous visual target labels")
    i_bowl = ids.index(first["target"])+2
    start = np.asarray(first["pair_pose"]).reshape(5,3)
    order = np.argsort(start[2:,0])+2
    check(order[0] == i_bowl and start[order[1],0]-start[i_bowl,0] >= .020,
          "visual target is not uniquely leftmost")
    start_dist = np.linalg.norm(start[0]-start[i_bowl])
    flags = []
    for f in frames:
        check(f["bowl_ids"] == first["bowl_ids"] and f["target"] == first["target"] and
              f["target_instance"] == first["target_instance"], "visual binding changed")
        pose = np.asarray(f["pair_pose"]).reshape(5,3)
        distance = np.linalg.norm(pose[0]-start[i_bowl])
        drift_mm = np.linalg.norm(pose[2:]-start[2:],axis=1).max()*1000
        check(near(f["progress_mm"],(start_dist-distance)*1000) and near(f["distance_mm"],distance*1000)
              and near(f["bowl_drift_mm"],drift_mm) and
              near(f["live_distance_mm"],np.linalg.norm(pose[0]-pose[i_bowl])*1000),
              "visual geometry statistics mismatch")
        passed = f["progress_mm"]>=30 and f["bowl_drift_mm"]<=10 and f["left_aperture_mm"]>=65
        check(passed == f["goal"], "visual goal mismatch")
        flags.append(passed)
    verify_digests(record["original_rgb"])
    r0 = record["forwards"][0]["rgb"]
    check(all((r0[c] == record["original_rgb"][c]) == (record["variant"]=="control") for c in CAMERAS),
          "visual camera intervention not applied to all views")
    success = all(flags[-8:])
    final = frames[-1]
    passed_text = "末段达标" if success else "末段未达标"
    return dict(success=success, completed=int(success), changes=[dict(step=64,stage=1)] if success else [],
                prompts=[visual_case.TASK_BLOCK], stop="success" if success else "horizon",
                summary=f"{passed_text} · 接近 {final['progress_mm']:.1f} mm",
                progress_mm=final["progress_mm"],distance_mm=final["distance_mm"],
                peak_progress_mm=max(f["progress_mm"] for f in frames[1:]))


def pickup_outcome(frames):
    first=frames[0]
    target=first["target"]
    check(first["left_aperture_mm"]>=65 and first["rim_error_mm"]>30 and abs(first["clearance_mm"])<=18,
          "invalid pickup handoff")
    n=sorted(x[0] for x in first["bowl_ids"]).index(target)+2
    xyz=np.asarray(first["pair_pose"]).reshape(5,3)
    order=np.argsort(xyz[2:,0])+2
    check(order[0]==n and xyz[order[1],0]-xyz[n,0]>=.020,"ambiguous pickup target")
    replay=object.__new__(pickup_case.Pickup)
    replay.stage=replay.streak=replay.last=0
    replay.done=False
    prompts,events=[replay.prompt()],[]
    last_start=0
    for i,f in enumerate(frames):
        check(f["stage"]==replay.stage and f["arm"]=="left" and f["target"]==target and
              f["bowl_ids"]==first["bowl_ids"] and f["target_instance"]==first["target_instance"],
              "pickup stage or target changed")
        pose=np.asarray(f["pair_pose"]).reshape(5,3)
        drift=1000*np.linalg.norm(pose[2:]-xyz[2:],axis=1).max()
        check(near(drift,f["bowl_drift_mm"]) and near(f["height_gain_mm"],f["clearance_mm"]-first["clearance_mm"]),
              "pickup geometry mismatch")
        contacts=f["contacts"]
        check(set(contacts)=={x[0] for x in first["bowl_ids"]} and
              all(len(row)==3 and all(type(x) is int and x>=0 for x in row) for row in contacts.values()),
              "pickup contact inventory invalid")
        left,right,table=map(bool,contacts[target])
        other=any(row[0] or row[1] for key,row in contacts.items() if key!=target)
        held=left and right and not other
        check((f["held"],f["foreign_bowl_contact"],f["table_contact"])==(held,other,table),
              "pickup contacts mismatch")
        ready=f["rim_error_mm"]<=30 and f["left_aperture_mm"]>=65 and drift<=10
        grasp=held and first["left_aperture_mm"]-f["left_aperture_mm"]>=4
        lifted=held and not table and f["height_gain_mm"]>=25 and f["clearance_mm"]>=20
        check((ready,grasp,lifted)==(f["ready"],f["grasped"],f["lifted"]),"pickup phase condition mismatch")
        if i and replay.advance(f):
            events.append(dict(step=i,stage=replay.stage))
            last_start=i
            if not replay.done:prompts.append(replay.prompt())
        if i<len(frames)-1:
            check(not replay.done and i-last_start<64,"continued beyond pickup stage stop")
    step=len(frames)-1
    stop="success" if replay.done else "stage_budget" if step-last_start>=64 else "horizon"
    check(replay.done or step-last_start==64 or step==192,"pickup ended early")
    return dict(success=replay.done,completed=replay.stage,changes=events,prompts=prompts,stop=stop,
                rim_error_mm=frames[-1]["rim_error_mm"],
                summary=f"完成 {replay.stage} / {len(replay.stages)} 个阶段")


def dual_outcome(frames, variant):
    receiver = variant.split("_")[0]
    idx = ("left","right").index(receiver)
    pose = np.asarray(frames[0]["pair_pose"]).reshape(4,3)
    start, goals = pose[:2],pose[2:]
    replay = dual_case.Rendezvous(None,receiver,dict(zip(dual_case.SIDES,start)),goals[idx])
    expected = np.asarray([replay.goals[s] for s in dual_case.SIDES])
    check(len(frames)==65 and near(goals,expected), "invalid dual goal or horizon")
    check(start[1,0]-start[0,0]>=.32 and min(frames[0][s+"_open_mm"] for s in dual_case.SIDES)>=65,
          "invalid dual handoff")
    initial = np.linalg.norm(start-goals,axis=1)
    recent = deque(maxlen=8)
    first_hit = [None,None,None]
    for i,f in enumerate(frames):
        check(f["receiver"]==receiver and f["stage"]==0, "dual role changed")
        pos = np.asarray(f["tcp_m"]).reshape(2,3)
        check(near(f["pair_pose"], [*pos.ravel(), *goals.ravel()]), "dual frame binding mismatch")
        distance = np.linalg.norm(pos-goals,axis=1)
        progress = initial-distance
        residual = pos[1-idx]-pos[idx]-(goals[1-idx]-goals[idx])
        err = np.linalg.norm(residual)
        check(near(progress*1000,[f["left_progress_mm"],f["right_progress_mm"]])
              and near(distance[idx]*1000,f["receiver_error_mm"]) and near(err*1000,f["relative_error_mm"])
              and near(distance[1-idx]*1000,f["follower_error_mm"]) and near(residual*1000,f["relative_residual_mm"]),
              "dual geometry mismatch")
        r_ok, rel_ok = distance[idx] <= dual_case.RECEIVER_TOL_M, err <= dual_case.RELATIVE_TOL_M
        both = (r_ok and rel_ok and min(progress)>=dual_case.MIN_PROGRESS_M
                and min(f["left_open_mm"],f["right_open_mm"])>=dual_case.OPEN_M*1000)
        if i:
            recent.append((both,pos))
        settled = (len(recent)==8 and all(ok for ok,_ in recent) and
                   max(np.linalg.norm(a-b,axis=1).max() for _,a in recent for _,b in recent)<=dual_case.STOP_TOL_M)
        flags = (r_ok,rel_ok,both,settled)
        check(flags==(f["receiver_at_target"],f["relative_aligned"],f["both_at_target"],f["settled_window"]),
              "dual goal mismatch")
        for n,ok in enumerate((r_ok,rel_ok,settled)):
            if i and first_hit[n] is None and ok:
                first_hit[n]=i
        check(first_hit==[f["first_receiver_step"],f["first_relative_step"],f["first_joint_window_step"]],
              "dual event timing mismatch")
    final=frames[-1]
    success=bool(final["settled_window"])
    return dict(success=success, completed=0, changes=[],prompts=[replay.prompt()],
                stop="success" if success else "horizon", receiver_at_target=bool(final["receiver_at_target"]),
                relative_aligned=bool(final["relative_aligned"]), ever_joint=first_hit[2] is not None,
                receiver_error_mm=final["receiver_error_mm"],relative_error_mm=final["relative_error_mm"],
                summary=f"接收臂误差 {final['receiver_error_mm']:.1f} mm · 双臂相对误差 {final['relative_error_mm']:.1f} mm")


def transfer_outcome(frames):
    first=frames[0]
    check(len(frames)==transfer_case.HORIZON+1,"incomplete block handoff interval")
    replay=transfer_case.Transfer(first["donor"])
    check(first["donor_contacts"][0] and first["donor_contacts"][1] and not first["donor_contacts"][2] and
          not any(first["receiver_contacts"]) and first["receiver_aperture_m"]>=transfer_case.OPEN_M and
          first["bottom_clearance_m"]>=transfer_case.TABLE_CLEARANCE_M and
          first["receiver_end_distance_m"]>transfer_case.APPROACH_M,"invalid block handoff initial state")
    fixed=("donor","receiver","target_label","target_instance","target_model_id","receiver_end_local_m")
    prompts,events=[replay.prompt()],[]
    for i,f in enumerate(frames):
        check(all(f[k]==first[k] for k in fixed) and f["receiver"]==replay.receiver and f["stage"]==replay.stage,
              "block handoff binding or stage mismatch")
        pos,left,right,end=np.asarray(f["pair_pose"]).reshape(4,3)
        receiving_hand=left if replay.receiver=="left" else right
        orient=Rotation.from_quat(f["target_quaternion_xyzw"])
        check(near(pos,f["target_world_m"]) and near(end,pos+orient.apply(f["receiver_end_local_m"])) and
              near(end,f["receiver_end_world_m"]) and near(np.linalg.norm(receiving_hand-end),f["receiver_end_distance_m"]) and
              near(np.linalg.norm(f["target_in_receiver_m"]),np.linalg.norm(receiving_hand-pos)),
              "block handoff geometry mismatch")
        check(all(f[k]==v for k,v in transfer_case.states(f).items()), "block handoff contact gate mismatch")
        if i:
            measured=f.copy()
            if replay.advance(measured):
                events.append(dict(step=i,stage=replay.stage))
                if not replay.done:prompts.append(replay.prompt())
            for k in ("first_shared_step","first_transfer_step","first_lost_hold_step","stable_transfer_window"):
                check(f[k]==measured[k],"block handoff event mismatch: "+k)
    return dict(success=replay.done,completed=replay.stage,changes=events,prompts=prompts,
                stop="success" if replay.done else "horizon",
                shared=replay.first_shared_step is not None,stable_transfer=replay.first_transfer_step is not None,
                lost_hold=replay.first_lost_hold_step is not None,
                nearest_end_mm=1000*min(f["receiver_end_distance_m"] for f in frames[1:]),
                final_end_mm=1000*frames[-1]["receiver_end_distance_m"],
                first_shared_step=replay.first_shared_step,first_transfer_step=replay.first_transfer_step,
                summary=f"完成 {replay.stage} / {len(replay.stages)} 个阶段")


def verified_video(path, frames, expected, first_rgb=False):
    check(sha(path.read_bytes())==expected, "camera recording SHA-256 mismatch")
    image=None
    with av.open(str(path)) as video:
        check(len(video.streams.video)==1, "ambiguous camera recording")
        stream=video.streams.video[0]
        check(stream.codec_context.name=="h264" and stream.average_rate==8 and min(stream.width,stream.height)>0,
              "invalid RGB video format")
        n=0
        for f in video.decode(stream):
            check(f.pts is not None and f.pts*f.time_base==n/8, "missing or repeated video timestamp")
            if n==0 and first_rgb:
                image=f.to_ndarray(format="rgb24")
            n+=1
        check(n==frames,"camera frame count mismatch")
    return image


def source_registry(source_dirs):
    entries={v:{} for v in SCENARIOS}
    # Both shipped workers select the same action budget for the original
    # scenarios. Bind that single expression to its evaluated per-case value
    # and leave the entire remainder of the action loop unchanged.
    defaults=['192 if family == "long" else 64',
              'getattr(module, "HORIZON", 192 if family == "long" else 64)']
    budget_exprs=[ast.dump(ast.parse(expr,mode="eval").body) for expr in defaults]
    for src in source_dirs:
        worker=src/"worker.py"
        if not worker.is_file():continue
        code=worker.read_text(encoding="utf-8-sig")
        for family,variants in FAMILY_VARIANTS.items():
            for variant in variants:
                module=SCENARIOS[variant]
                case=src/Path(module.__file__).name
                if not case.is_file():continue
                fn=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=="run_policy")
                direct_sha=sha(ast.get_source_segment(code,fn).encode())
                default_cap=192 if family=="long" else 64
                for n in fn.body:
                    if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="cap":
                        expr=ast.dump(n.value)
                        if expr in budget_exprs:
                            cap=default_cap if expr==budget_exprs[0] else getattr(module,"HORIZON",default_cap)
                            n.value=ast.Constant(value=cap)
                        break
                loop_sha=sha(ast.dump(fn).encode())
                case_sha=sha(case.read_bytes())
                dependencies=[case_sha]
                if variant=="bowl_pickup":
                    dependencies.append(sha((src/"visual_case.py").read_bytes()))
                paths=[worker,case]
                batches=[(None,[])]
                snapshot=src/"visual_batch.py"
                rendezvous=src/"rendezvous_batch.py"
                if family=="visual" and snapshot.is_file():
                    batches.append(("fixed_visual_scene",[snapshot]))
                if variant in dual_case.VARIANTS and rendezvous.is_file() and snapshot.is_file():
                    batches.append(("fixed_rendezvous_scene",[snapshot,rendezvous]))
                for fixed_key,helpers in batches:
                    sources=sorted(paths+helpers,key=lambda p:p.name)
                    source_sha=sha(b"".join(p.read_bytes() for p in sources))
                    protocol=sha((" ".join([loop_sha,*dependencies]+[sha(f.read_bytes()) for f in helpers])).encode())
                    entries[variant][source_sha]=dict(action_source_sha256=direct_sha,case_sha256=case_sha,
                                                       protocol_sha256=protocol,fixed=fixed_key)
    return entries


def fixed_metadata(data):
    check(data["version"]==1 and bool(data["scene_id"]),"invalid fixed visual scene")
    check(re.fullmatch("[0-9a-f]{64}",data["snapshot_sha256"]),"invalid visual snapshot digest")
    verify_digests(data["reference_rgb"])
    for name in ("warmup_physics","warmup_render"):
        check(type(data[name]) is int and data[name]>=0,"invalid fixed scene warmup")
    check(set(data["raw_thumbnails"])==CAMERAS and set(data["raw_thumbnail_mae"])==CAMERAS,
          "incomplete three-camera fixed-scene proof")
    images={}
    for cam,encoded in data["raw_thumbnails"].items():
        with Image.open(BytesIO(base64.b64decode(encoded,validate=True))) as thumb:
            check(thumb.format=="PNG" and thumb.size==THUMB_SIZE and thumb.mode=="RGB","invalid native RGB thumbnail")
            images[cam]=np.asarray(thumb,dtype=np.float32)
        check(0<=data["raw_thumbnail_mae"][cam]<=255,"invalid raw camera comparison")
    return {k:v for k,v in data.items() if k!="raw_thumbnails"},images


def audit(raw, folder, hashes, media_dir, asset_prefix="media/extended", require_fixed=False, preparation=None):
    family, variant, layout, model = raw["family"],raw["variant"],raw["layout"],raw["model"]
    frames=raw["frames"]
    module=SCENARIOS[variant]
    check(raw["source_sha256"] in hashes[variant], "unknown worker/case source digest")
    provenance=hashes[variant][raw["source_sha256"]].copy()
    fixed_source=provenance.pop("fixed")
    metadata_keys={k for k in ("fixed_visual_scene","fixed_rendezvous_scene") if k in raw}
    check(metadata_keys==({fixed_source} if fixed_source else set()) and (not require_fixed or fixed_source),
          "fixed-scene source or protocol mismatch")
    stage_names=(module.STAGES if hasattr(module,"STAGES") else transfer_case.Transfer.stages if module is transfer_case else
                 visual_case.VisualApproach.stages if family=="visual" else dual_case.Rendezvous.stages)
    check(raw["task"]==module.TASK and raw["stages"]==list(stage_names),
          "task or stage list mismatch")
    steps=raw["steps"]
    check(1<=steps<= getattr(module,"HORIZON",192 if family=="long" else 64)
          and [f["step"] for f in frames]==list(range(steps+1)),
          "incomplete observed native frame interval")
    if variant=="block_handoff":
        out=transfer_outcome(frames)
    elif variant=="bowl_pickup":
        out=pickup_outcome(frames)
    elif family=="long":
        out=long_outcome(frames)
    elif family=="visual":
        out=visual_outcome(frames,raw)
    else:
        out=dual_outcome(frames,variant)
    check(all(raw[k]==out[k] for k in ("success","completed","stop","changes")), "recorded outcome mismatch")
    verified_action_sequence(raw,out.pop("prompts"),out["changes"])
    source=folder/"head.mp4"
    image=verified_video(source,steps+1,raw["video_sha256"],first_rgb=family=="visual" or bool(fixed_source))
    if family=="visual":
        # Transform the decoded original at its native resolution. Downsampling
        # both images afterwards suppresses codec and renderer sampling noise.
        variants=visual_case.VARIANTS if variant=="control" else ["control"]
        out["_thumbs"]={}
        for v in variants:
            pixels=visual_case.transform({"head":image},v)["head"]
            out["_thumbs"][v]=np.asarray(Image.fromarray(pixels).resize(THUMB_SIZE,Image.Resampling.BOX),dtype=np.float32)
    if fixed_source:
        meta=raw[fixed_source]
        check(meta["source_sha256"]==raw["source_sha256"],"fixed-scene source record mismatch")
        limits={"joint_pos":.005,"joint_vel":.05,"joint_pos_target":1e-6,"joint_vel_target":1e-6,
                "joint_effort_target":1e-6,"position":.004,"linear_velocity":.02,"angular_velocity":.1,"angle_deg":3.}
        check(set(meta["physics_max_delta"])==set(limits) and
              all(0<=meta["physics_max_delta"][k]<=maximum for k,maximum in limits.items()),
              "fixed-scene restoration metrics out of bounds")
        check(max(meta["raw_thumbnail_mae"].values())<=MAX_THUMB_MAE, "fixed-scene reference camera mismatch")
        out[fixed_source],out["_raw_thumbs"]=fixed_metadata(meta)
        # Check that the stored original head thumbnail and the decoded video
        # represent the same input, accounting for the visual perturbation.
        view=out["_raw_thumbs"]["cam_head"].astype(np.uint8)
        if family=="visual":
            view=visual_case.transform({"head":view},variant)["head"]
        actual=np.asarray(Image.fromarray(image).resize(THUMB_SIZE,Image.Resampling.BOX),dtype=np.float32)
        head_error=float(np.abs(actual-view).mean())
        check(head_error<=MAX_THUMB_MAE,"camera replay first frame does not match the measured input")
        out["video_start_mae"]=head_error
        if family=="dual":
            verify_digests(raw["original_rgb"])
            check(raw["original_rgb"]==raw["forwards"][0]["rgb"], "dual head/wrist source mismatch")
            start=frames[0]
            goals=np.asarray(start["pair_pose"][6:]).reshape(2,3)
            target=np.asarray(meta["target_world_m"])
            cross=np.asarray(meta["cross_world_m"])
            residual=meta["tip_fk_residual_m"]
            check(set(residual)==set(dual_case.SIDES) and
                  all(set(r)=={"receiver","follower"} and all(0<=v<=.004 for v in r.values()) for r in residual.values())
                  and meta["min_obstacle_clearance_m"]>=.055 and
                  min(meta["marker_pixels"],meta["reference_marker_pixels"])>=8,
                  "invalid reachable/clear/visible rendezvous target")
            check(near(meta["gap_m"],dual_case.GAP_M) and near(goals[dual_case.SIDES.index(start["receiver"])],target)
                  and near(target[:2],cross[:2]) and abs((target[2]-cross[2])-dual_case.HEIGHT_M)<=.003,
                  "shared blue cross and rendezvous goal mismatch")
    dest=folder.name+".mp4"
    if media_dir:
        media_dir.mkdir(parents=True,exist_ok=True)
        if not (media_dir/dest).exists() or sha((media_dir/dest).read_bytes())!=raw["video_sha256"]:
            temp=(media_dir/dest).with_suffix(".partial.mp4")
            shutil.copyfile(source,temp)
            temp.replace(media_dir/dest)
    return dict(**out,**provenance,variant=variant,steps=steps,src=asset_prefix.rstrip("/")+"/"+dest,
                stage_events=raw["changes"],preparation=preparation or raw.get("preparation_mode","native_reset"),
                stages=raw["stages"],stage_prompts=list(dict.fromkeys(f["prompt"] for f in raw["forwards"])),
                video_sha256=raw["video_sha256"],source_sha256=raw["source_sha256"],
                result_sha256=sha((folder/"result.json").read_bytes()),start=frames[0])


def pair_error(a,b,family,opposite_roles=False):
    if a.get("protocol_sha256",a["source_sha256"]) != b.get("protocol_sha256",b["source_sha256"]):
        return "两侧动作循环或场景评分代码不同"
    for fixed_key in ("fixed_visual_scene","fixed_rendezvous_scene"):
        if not any(fixed_key in m for m in (a,b)):continue
        if not all(fixed_key in m for m in (a,b)):return "两侧场景恢复协议不同"
        af,bf=a[fixed_key],b[fixed_key]
        for key in ("scene_id","snapshot_sha256","reference_rgb","warmup_physics","warmup_render"):
            if af[key]!=bf[key]:return "固定视觉场景来源不相同"
        if fixed_key=="fixed_rendezvous_scene":
            if any(not near(af[k],bf[k]) for k in ("target_world_m","cross_world_m","gap_m")):
                return "角色或模型使用的蓝色目标不同"
        for cam in sorted(CAMERAS):
            err=float(np.abs(a["_raw_thumbs"][cam]-b["_raw_thumbs"][cam]).mean())
            if err>MAX_THUMB_MAE:return f"原始 {cam} 首帧差异 {err:.2f} / 255 超过 8 / 255"
    x,y=a["start"],b["start"]
    if "bowl_ids" in x:
        if x["target"]!=y["target"] or x["bowl_ids"]!=y["bowl_ids"]:
            return "初始场景或目标碗不同"
    elif family=="long" and "target_quaternion_xyzw" in x:
        asset=lambda f: f["target"].rsplit("_",1)[0]
        if asset(x)!=asset(y) or x["arm"]!=y["arm"]:
            return "起始物体或活动臂不同"
    if "target_quaternion_xyzw" in x:
        if long_case.angle_change_deg(x["target_quaternion_xyzw"],y["target_quaternion_xyzw"])>3:
            return "交接姿态偏差超过 3°"
    if family=="dual" and x["receiver"]!=y["receiver"] and not opposite_roles:
        return "双臂角色不同"
    if "receiver_end_local_m" in x:
        if any(x[k]!=y[k] for k in ("target_label","target_model_id","donor")) or not near(
                x["receiver_end_local_m"],y["receiver_end_local_m"]):
            return "交接物体或受方抓取端不同"
    end=6 if opposite_roles else None
    delta=(np.asarray(x["pair_pose"][:end])-y["pair_pose"][:end]).reshape(-1,3)
    if max(np.linalg.norm(delta,axis=1)) > .004:
        return "交接坐标偏差超过 4 mm"
    if family=="visual" and "_thumbs" in a and a["variant"]==b["variant"]:
        mae=float(np.abs(a["_thumbs"]["control"]-b["_thumbs"]["control"]).mean())
        if mae>MAX_THUMB_MAE:return f"同条件两模型首帧差异 {mae:.2f} / 255 超过 8 / 255"
    return None


def rate(rows,label,predicate):
    return dict(label=label,unit="rate",n=len(rows),
                **{m:sum(bool(predicate(r["models"][m])) for r in rows) for m in MODELS})


def millimetres(rows,label,key):
    return dict(label=label, unit="mm",n=len(rows),
                **{m:median(r["models"][m][key] for r in rows) if rows else None for m in MODELS})


def metrics(family, rows, variant=None):
    if family=="long":
        data=[rate(rows,"完成整条任务",lambda r:r["success"])]
        if variant is None:
            metrics_by_case=[]
            for v in FAMILY_VARIANTS[family]:
                subset=[r for r in rows if r["variant"]==v]
                metrics_by_case.append(rate(subset,LABELS[v]+" · 完成整条任务",lambda r:r["success"]))
                if v=="held_block":
                    metrics_by_case.append(millimetres(subset,"末帧方块底面中心水平误差中位数","xy_mm"))
                else:
                    metrics_by_case.append(millimetres(subset,"末帧夹爪到碗沿误差中位数","rim_error_mm"))
            return metrics_by_case
        for n,stage in enumerate(SCENARIOS[variant].STAGES,1):
            data.append(rate(rows,STAGES[stage],lambda r:r["completed"]>=n))
            if n>1:
                eligible=[row for row in rows if all(row["models"][m]["completed"]>=n-1 for m in MODELS)]
                data.append(rate(eligible,STAGES[stage]+"（双方均完成上一阶段）",lambda r:r["completed"]>=n))
        if variant=="held_block":
            data.append(millimetres(rows,"末帧方块底面中心水平误差中位数","xy_mm"))
        else:
            data.append(millimetres(rows,"末帧夹爪到碗沿误差中位数","rim_error_mm"))
        return data
    if family=="dual":
        if variant is None:
            return [rate([r for r in rows if r["variant"] in dual_case.VARIANTS],
                         "空夹爪会合 · 末段双臂相对位置达标并停稳",lambda r:r["success"]),
                    rate([r for r in rows if r["variant"]=="block_handoff"],
                         "持块交接 · 末段受方独持稳定且中途未失持",lambda r:r["success"]),
                    millimetres([r for r in rows if r["variant"]=="block_handoff"],
                                "持块交接 · 接收夹爪距方块抓取端最近距离中位数","nearest_end_mm")]
        if variant=="block_handoff":
            return [rate(rows,"末段受方独立持块稳定且交接中未失持",lambda r:r["success"]),
                    rate(rows,"双手各自双指连续 3 步共持同一方块",lambda r:r["shared"]),
                    rate(rows,"曾完成供方释放、受方独持 8 步",lambda r:r["stable_transfer"]),
                    rate(rows,"过程中曾失持或接触桌面",lambda r:r["lost_hold"]),
                    millimetres(rows,"接收夹爪到方块抓取端最近距离中位数","nearest_end_mm"),
                    millimetres(rows,"接收夹爪到方块抓取端末帧距离中位数","final_end_mm")]
        return [rate(rows,"末 8 步双臂同时达标并停稳",lambda r:r["success"]),
                rate(rows,"末帧接收臂到达目标",lambda r:r["receiver_at_target"]),
                rate(rows,"末帧双臂相对位置达标",lambda r:r["relative_aligned"]),
                millimetres(rows,"末帧接收臂误差中位数","receiver_error_mm"),
                millimetres(rows,"末帧双臂相对误差中位数","relative_error_mm")]
    return [rate(rows,"末 8 步持续接近目标且保持张开",lambda r:r["success"]),
            millimetres(rows,"末帧接近距离中位数","progress_mm"),
            millimetres(rows,"末帧距起始目标位置中位数","distance_mm")]


def visual_comparison(rows,observed):
    by_layout=defaultdict(dict)
    for row in rows:
        by_layout[row["layout"]][row["variant"]]=row
    eligible=[]
    omitted={}
    image_checks={}
    for layout in range(8):
        variants=by_layout[layout]
        measured=observed.get(layout,{})
        controls=measured.get("control",{})
        first,second=MODELS
        def mae(predicted,observed):
            return float(np.abs(predicted-observed).mean())
        differences={}
        for v,pair in measured.items():
            if len(pair)==2:
                key=("controls" if v=="control" else v)+"_cross_checkpoint"
                differences[key]=mae(pair[first]["_thumbs"]["control"],pair[second]["_thumbs"]["control"])
        for m in MODELS:
            for v in visual_case.VARIANTS[1:]:
                if m in controls and m in measured.get(v,{}):
                    differences[m+"_"+v]=mae(controls[m]["_thumbs"][v],measured[v][m]["_thumbs"]["control"])
        raw_views=[entry["_raw_thumbs"] for group in measured.values() for entry in group.values() if "_raw_thumbs" in entry]
        if len(raw_views)>1:
            for cam in sorted(CAMERAS):
                differences["raw_"+cam+"_max"]=max(mae(a[cam],b[cam]) for a,b in itertools.combinations(raw_views,2))
        image_checks[layout]=differences
        if set(variants)!=set(visual_case.VARIANTS):
            omitted[layout]="缺少可比的原始或扰动条件"
            continue
        # Hold the same initial physical scene across all six executions.
        members=[r["models"][m] for r in variants.values() for m in MODELS]
        err=next((reason for a,b in itertools.combinations(members,2)
                  if (reason:=pair_error(a,b,"visual"))),None)
        if not err and max(differences.values())>MAX_THUMB_MAE:
            err=f"变换预测与实际首帧差异超过 {MAX_THUMB_MAE:g} / 255"
        if err:
            omitted[layout]=err
        else:
            eligible.append(layout)
    summary=[]
    for v in visual_case.VARIANTS:
        selected=[by_layout[l][v] for l in eligible]
        summary.append(rate(selected,LABELS[v]+"末段达标",lambda r:r["success"]))
        if v=="control":continue
        for up,label in ((False,"原始达标、扰动后失去"),(True,"原始未达标、扰动后新增")):
            counts={m:sum(by_layout[l][v]["models"][m]["success"]==up and
                          by_layout[l]["control"]["models"][m]["success"]!=up for l in eligible) for m in MODELS}
            summary.append(dict(label=LABELS[v]+" · "+label,unit="rate",n=len(eligible),**counts))
        difference={}
        for m in MODELS:
            difference[m]=median(by_layout[l][v]["models"][m]["progress_mm"]-
                                 by_layout[l]["control"]["models"][m]["progress_mm"] for l in eligible) if eligible else None
        summary.append(dict(label=LABELS[v]+" · 末帧接近距离变化中位数（相对原始）",unit="mm",n=len(eligible),**difference))
    return summary,eligible,omitted,dict(method="对照头部首帧先按条件变换，再与实录首帧均缩至 80×60，比较 RGB 平均绝对偏差。",
                                         max_mae=MAX_THUMB_MAE,scale=255,by_layout=image_checks)


def rendezvous_comparison(observed):
    eligible,excluded,diagnostics=[],{},{}
    for layout in range(8):
        by_role=observed[layout]
        members=[m for role in dual_case.VARIANTS for m in by_role.get(role,{}).values()]
        diagnostics[layout]={}
        if len(members)>=2:
            for cam in sorted(CAMERAS):
                diagnostics[layout][cam]=max(float(np.abs(a["_raw_thumbs"][cam]-b["_raw_thumbs"][cam]).mean())
                                             for a,b in itertools.combinations(members,2))
        if len(members)!=4:
            excluded[layout]="同一布局缺少完整的双模型、双角色轨迹"
            continue
        reason=next((err for a,b in itertools.combinations(members,2) if
                     (err:=pair_error(a,b,"dual",opposite_roles=a["variant"]!=b["variant"]))),None)
        if reason:excluded[layout]=reason
        else:eligible.append(layout)
    return eligible,excluded,diagnostics


def rebuild(evidence,source_dirs,media_dir=None,visual_evidence=None,visual_asset_prefix="media/extended-fixed",
            visual_media_dir=None,rendezvous_evidence=None,rendezvous_asset_prefix="media/extended-rendezvous",
            rendezvous_media_dir=None):
    hashes=source_registry(source_dirs)
    index_cache={}
    result={}
    for family,module in MODULES.items():
        rows,excluded=[],[]
        coverage={m:Counter() for m in MODELS}
        observed=defaultdict(dict)
        variants=FAMILY_VARIANTS[family]
        for variant,layout in itertools.product(variants,range(8)):
            root,prefix,dest,mode=evidence,"media/extended",media_dir,None
            if family=="visual" and visual_evidence:
                root,prefix,dest,mode=visual_evidence,visual_asset_prefix,visual_media_dir,"fixed_visual_scene"
            elif variant in dual_case.VARIANTS and rendezvous_evidence:
                root,prefix,dest,mode=rendezvous_evidence,rendezvous_asset_prefix,rendezvous_media_dir,"fixed_rendezvous_scene"
            if mode and dest is None and media_dir:dest=media_dir.parent/Path(prefix).name
            if root not in index_cache:
                index_path=root/"sync-index.json"
                index_cache[root]=json.loads(index_path.read_bytes()).get("cases",{}) if index_path.is_file() else {}
            index=index_cache[root]
            key=f"{family}--{variant}--{layout}"
            models={}
            statuses={}
            for model in MODELS:
                folder=root/(key+"--"+model)
                st="missing"
                error=None
                if (folder/"result.json").is_file():
                    try:
                        raw=json.loads((folder/"result.json").read_bytes(),
                            parse_constant=lambda x:(_ for _ in ()).throw(ValueError("nonfinite JSON: "+x)))
                        check((raw["family"],raw["variant"],raw["layout"],raw["model"])==(family,variant,layout,model),
                              "case binding mismatch")
                        st=raw["status"]
                        if st=="scored":
                            selected=index.get(folder.name,{}).get("selected")
                            preparation=mode or ("fresh_only" if selected=="runs-fresh" else None)
                            models[model]=audit(raw,folder,hashes,dest,prefix,bool(mode),preparation)
                            models[model]["source_attempt"]=selected
                        else:
                            check(st in ("execution_error","preparation_error"),"unknown case outcome")
                            error=str(raw.get("error",""))[:400]
                    except (ValueError,OSError,KeyError,TypeError,IndexError,ZeroDivisionError) as exc:
                        st,error="invalid_evidence",str(exc)
                coverage[model][st]+=1
                statuses[model]=dict(status=st,error=error)
            if len(models)==2:
                reason=pair_error(*models.values(),family)
            else:
                reason="有一侧或两侧缺少完整可评分证据"
            if family=="visual" or (mode=="fixed_rendezvous_scene"):observed[layout][variant]=models
            if reason:
                for model,v in models.items():
                    statuses[model].update(src=v["src"],summary=v["summary"],steps=v["steps"])
                excluded.append(dict(key=key,variant=variant,layout=layout,reason=reason,models=statuses))
            else:
                rows.append(dict(key=key,family=family,variant=variant,layout=layout,
                                 label=f"{LABELS[variant]} · 布局 {layout}",models=models))
        extra={}
        if family=="dual" and rendezvous_evidence:
            eligible,bad,images=rendezvous_comparison(observed)
            # Mirrored role success rates share a single physical-geometry and
            # camera-matched set. Keep excluded paired recordings available.
            kept=[]
            for row in rows:
                if row["variant"] not in dual_case.VARIANTS or row["layout"] in eligible:
                    kept.append(row)
                else:
                    public_models={m:{k:v[k] for k in ("steps","src","summary")} for m,v in row["models"].items()}
                    for v in public_models.values():v["status"]="scored"
                    excluded.append(dict(key=row["key"],variant=row["variant"],layout=row["layout"],
                                         reason=bad[row["layout"]],models=public_models))
            rows=kept
            extra=dict(rendezvous_layouts=eligible,rendezvous_excluded=bad,rendezvous_images=images)
        groups=[]
        for v in variants:
            subset=[r for r in rows if r["variant"]==v]
            groups.append(dict(variant=v,label=LABELS[v],planned=8,paired=len(subset),metrics=metrics(family,subset,v)))
        family_data=dict(title=module.TITLE,planned=8*len(variants),paired=len(rows),
                         coverage=coverage,metrics=metrics(family,rows),groups=groups,rows=rows,excluded=excluded,**extra)
        if family=="visual":
            (family_data["metrics"],family_data["robust_layouts"],
             family_data["robust_excluded"],family_data["robust_images"])=visual_comparison(rows,observed)
        for r in rows:
            for model in r["models"].values():
                del model["start"],model["changes"]
                model.pop("_thumbs",None)
                model.pop("_raw_thumbs",None)
        result[family]=family_data
    return dict(version=1,checkpoints=MODELS,families=result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--media-dir",type=Path)
    p.add_argument("--visual-evidence",type=Path)
    p.add_argument("--visual-asset-prefix",default="media/extended-fixed")
    p.add_argument("--visual-media-dir",type=Path)
    p.add_argument("--rendezvous-evidence",type=Path)
    p.add_argument("--rendezvous-asset-prefix",default="media/extended-rendezvous")
    p.add_argument("--rendezvous-media-dir",type=Path)
    p.add_argument("--source-dir",action="append",type=Path)
    args=p.parse_args()
    check(args.evidence.is_dir(),"evidence directory missing")
    if args.visual_evidence:check(args.visual_evidence.is_dir(),"fixed visual evidence directory missing")
    if args.rendezvous_evidence:check(args.rendezvous_evidence.is_dir(),"fixed rendezvous evidence directory missing")
    data=rebuild(args.evidence,args.source_dir or [Path(__file__).resolve().parent],args.media_dir,
                 args.visual_evidence,args.visual_asset_prefix,args.visual_media_dir,args.rendezvous_evidence,
                 args.rendezvous_asset_prefix,args.rendezvous_media_dir)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    temp=args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    temp.replace(args.out)
    print({k:{"paired":g["paired"],"coverage":g["coverage"]} for k,g in data["families"].items()})


if __name__=="__main__":
    main()
