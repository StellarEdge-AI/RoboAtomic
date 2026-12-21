"""RoboDojo spatial trial utilities. Isaac imports occur after app launch."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def write(path, value):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,allow_nan=False,separators=(",",":")),encoding="utf8")
    temp.replace(path)


def tcp(adapter,arm):
    state=adapter.state()["arms"][arm]
    pose=state["ee_pose"]
    rotation=Rotation.from_quat(pose["quaternion_xyzw"])
    return np.asarray(pose["position_m"])+rotation.apply([.1501,0,0]),rotation


def drive(adapter,arm,translation,*,steps=18,rotate=None,free_rotation=False):
    """Solve preparation targets in measured TCP coordinates, then dispatch native joints."""
    from scipy.optimize import least_squares
    base=adapter.state()["arms"]
    pose=base[arm]["ee_pose"]
    initial=np.asarray(base[arm]["q_rad"])
    joints={j["name"]:j for j in adapter.robot_model["joints"]}
    chain=[joints[n] for n in base[arm]["joint_names"]]
    def fk(q):
        t=np.eye(4)
        for j,v in zip(chain,q):
            motion=np.eye(4)
            motion[:3,:3]=Rotation.from_rotvec(np.asarray(j["axis"])*v).as_matrix()
            t=t@j["T_parent_joint"]@motion
        return t
    wrist=np.eye(4)
    wrist[:3,3]=pose["position_m"]
    wrist[:3,:3]=Rotation.from_quat(pose["quaternion_xyzw"]).as_matrix()
    world=wrist@np.linalg.inv(fk(initial))
    start,orientation=tcp(adapter,arm)
    desired=start+translation
    desired_rot=rotate*orientation if rotate is not None else orientation
    def residual(q):
        t=world@fk(q)
        pos=t[:3,3]+.1501*t[:3,0]
        angle=(desired_rot.inv()*Rotation.from_matrix(t[:3,:3])).as_rotvec()
        return np.r_[pos-desired,angle*(.002 if free_rotation else .15),.00005*(q-initial)]
    low,high=np.asarray(adapter.arm_joint_limits[arm]).T
    seeds=[initial,(low+high)*.5,initial+.12*(high-low),initial-.12*(high-low)]
    candidates=[least_squares(residual,np.clip(seed,low+.001,high-.001),bounds=(low,high),
                              max_nfev=240,ftol=1e-12,xtol=1e-12,gtol=1e-12).x for seed in seeds]
    feasible=[q for q in candidates if np.linalg.norm(residual(q)[:3])<.002 and
              (free_rotation or np.linalg.norm(residual(q)[3:6])<.006)]
    end=min(feasible,key=lambda q:np.linalg.norm(q-initial)) if feasible else min(candidates,key=lambda q:np.linalg.norm(residual(q)))
    if np.linalg.norm(residual(end)[:3])>.005:
        raise ValueError(f"preparation TCP outside reachable workspace: target={desired} residual={residual(end)[:3]} limits={low},{high}")
    # Fixture setup precedes the policy handoff. Initialize the articulation in
    # the solved pose; the subsequent native hold measures its physical equilibrium.
    import torch
    rob=next(r for r in adapter.robot.robot_list if r.type=="target" and r.arm_name.startswith(arm))
    asset=adapter.robot.robot_key[adapter.robot.robot_list.index(rob)]
    indices=rob.arm_joint_indices
    q=torch.as_tensor(end,dtype=asset.data.joint_pos.dtype,device=asset.device).reshape(1,-1)
    asset.write_joint_state_to_sim(q,torch.zeros_like(q),joint_ids=indices)
    asset.set_joint_position_target(q,joint_ids=indices)
    for _ in range(4):
        row=[]
        for side in ("left","right"):
            row.extend(end if side==arm else base[side]["q_rad"])
            row.append(adapter.goals[side])
        if not adapter._native_action(row):
            raise ValueError("environment ended in preparation")


def refine_position(adapter,arm,goal,orientation=None):
    """Correct residual handoff error using the simulated articulation Jacobian."""
    import torch
    rob=next(r for r in adapter.robot.robot_list if r.type=="target" and r.arm_name.startswith(arm))
    asset=adapter.robot.robot_key[adapter.robot.robot_list.index(rob)]
    ids=list(rob.arm_joint_indices)
    body=asset.body_names.index(rob.ee_link_name)
    low,high=np.asarray(adapter.arm_joint_limits[arm]).T
    for _ in range(35):
        pos,rot=tcp(adapter,arm)
        error=goal-pos
        angular=(orientation*rot.inv()).as_rotvec() if orientation is not None else np.zeros(3)
        if np.linalg.norm(error)<.003 and np.linalg.norm(angular)<.06:
            break
        raw=asset.root_physx_view.get_jacobians()
        body_offset=len(asset.body_names)-raw.shape[1]
        joint_offset=raw.shape[-1]-len(asset.joint_names)
        J=raw[0,body-body_offset].cpu().numpy()[:,[j+joint_offset for j in ids]]
        lever=rot.apply([.1501,0,0])
        Jp=J[:3]+np.cross(J[3:].T,lever).T
        weight=.11 if orientation is not None else .005
        system=np.vstack([Jp,weight*J[3:],.02*np.eye(len(ids))])
        dq=np.linalg.lstsq(system,np.r_[error,weight*angular,np.zeros(len(ids))],rcond=None)[0]
        current=asset.data.joint_pos[0,ids].cpu().numpy()
        command=np.clip(current+np.clip(dq,-.16,.16),low,high)
        q=torch.as_tensor(command,dtype=asset.data.joint_pos.dtype,device=asset.device).reshape(1,-1)
        asset.write_joint_state_to_sim(q,torch.zeros_like(q),joint_ids=ids)
        asset.set_joint_position_target(q,joint_ids=ids)
        adapter.env.sim_step()
    arms=adapter.state()["arms"]
    row=[v for side in ("left","right") for v in [*arms[side]["q_rad"],adapter.goals[side]]]
    if not adapter._native_action(row):
        raise ValueError("fixture ended during Jacobian correction")


# Pose-referenced visual annotations. Reset for each independently prepared trial.
MARKERS = {}
FRONT_DOTS = []


def marker(name, center, dimensions, angle=0.0):
    half=np.asarray(dimensions)[:2]/2
    offsets=np.array([[x*half[0], y*half[1], 0.] for x,y in [(-1,-1), (1,-1), (1,1), (-1,1)]])
    MARKERS[name]=np.asarray(center)+Rotation.from_euler("z",angle,degrees=True).apply(offsets)


def mark_cross(center):
    marker("BarX",center,[.048,.006,.001])
    marker("BarY",center,[.006,.048,.001])


def annotated_frame(adapter):
    from PIL import Image,ImageDraw
    from dojo_bench.sim_runtime.ee_chunk import native_policy_frame
    imgs,state,instruction=native_policy_frame(adapter.native_policy_observation())
    if not MARKERS and not FRONT_DOTS:
        return imgs,state,instruction,0
    camera="cam_head"
    T=np.asarray(adapter._camera_pose(camera)["T_world_camera"])
    K=np.asarray(adapter.camera_calibration["cameras"][camera]["K"])
    im=Image.fromarray(imgs[camera])
    mask=Image.new("1",im.size)
    for corners in MARKERS.values():
        optical=(corners-T[:3,3])@T[:3,:3]
        if np.any(optical[:,2]<=0):
            continue
        proj=optical@K.T
        xy=[tuple(p) for p in proj[:,:2]/proj[:,2:]]
        ImageDraw.Draw(mask).polygon(xy,fill=1)
    pixels=int(np.asarray(mask).sum())
    im.paste((0,194,255),mask=mask)
    for dot in FRONT_DOTS:
        optical=(dot()-T[:3,3])@T[:3,:3]
        if optical[2]>0:
            u,v=(K@optical)[:2]/optical[2]
            if 2<=u<im.width-2 and 2<=v<im.height-2:
                ImageDraw.Draw(im).ellipse((u-2,v-2,u+2,v+2),fill=(255,52,25))
                pixels+=13
    imgs[camera]=np.asarray(im)
    return imgs,state,instruction,pixels


def verify_marker(adapter, folder):
    if MARKERS or FRONT_DOTS:
        _,_,_,pixels=annotated_frame(adapter)
        write(folder/"marker.json",dict(visible_head_pixels=pixels,mode="projected_goal_overlay"))
        if pixels<8:
            raise ValueError(f"head camera target has only {pixels} pixels")


def blue_cross_goal(adapter,scene,layout,*,candidates=None,relocated=None):
    table=scene.table([])
    x,y,z=-.21,-.11,table["top_z_m"]
    # Choose a visible, unoccupied tabletop patch deterministically for this layout.
    objects=[o for o in scene.objects([]) if o["inst"]!=relocated]
    if candidates is None:
        a=2*math.pi*layout/8
        candidates=[(x+dx+.025*math.cos(a),y+dy+.025*math.sin(a)) for dx,dy in
                    [(0,0),(-.075,0),(0,-.065),(.07,0),(-.07,-.065),(.07,-.065),(0,.07)]]
        candidates.extend((gx,gy) for gx in [-.24,-.15,-.06,.06,.15,.24]
                          for gy in [-.15,-.08,-.21,-.02])
    for gx,gy in candidates:
        goal=np.array([gx,gy,z+.001])
        def clear(o):
            if o.get("bbox_local_min_m") is None:
                raise ValueError("unknown scene object bounds")
            local=Rotation.from_quat(o["quaternion_xyzw"]).inv().apply(goal-np.asarray(o["position_m"]))
            outside=np.maximum(np.maximum(np.asarray(o["bbox_local_min_m"])-local,
                                         local-np.asarray(o["bbox_local_max_m"])),0)
            return np.linalg.norm(outside)>.032
        if all(clear(o) for o in objects):
            mark_cross(goal)
            return goal+[0,0,.049]
    raise ValueError("no clear visible marker patch")


def point_trial(adapter,scene,case):
    distance={"near":.015,"offset":.045,"offset_rotated":.075}[case["level"]]
    angle=math.pi*case["layout"]/4+(.7854 if case["level"]=="offset_rotated" else 0)
    for arm in ("left","right"):
        position,_=tcp(adapter,arm)
        candidates=[position[:2]+distance*np.array([math.cos(angle+i*math.pi/4),math.sin(angle+i*math.pi/4)])
                    for i in range(8)]
        try:
            goal=blue_cross_goal(adapter,scene,case["layout"],candidates=candidates)
            break
        except ValueError as e:
            if str(e)!="no clear visible marker patch" or arm=="right":raise
    def observe(i):
        p,_=tcp(adapter,arm)
        x,y,z=(p-goal)*1000
        jaw=sum(abs(v) for v in adapter.state()["arms"][arm]["gripper"]["position_m"])
        return dict(step=i,x_mm=float(x),y_mm=float(y),z_mm=float(z),tilt_deg=0.,yaw_error_deg=0.,
                    held=False,detached=True,supported=False,region=True,open=jaw>=.065,tcp_world_m=p.tolist())
    return arm,goal.tolist(),observe,{}


SPATIAL_FULL_PROMPTS: dict[tuple[str, str], tuple[str, str]] = {
    ("3.1", "pen_holder"): (
        "Place the pen holder upright at the marked blue target on the table.",
        "Position and release the held pen holder upright in the center of the blue marker.",
    ),
    ("3.1", "dustpan"): (
        "Place the dustpan flat inside the marked blue outline on the table.",
        "Align the held dustpan inside the blue outline with its mouth facing the front edge of the table and release it.",
    ),
    ("3.1", "bowl"): (
        "Stack the bowls by placing the held bowl inside the center bowl.",
        "Lower and release the held bowl upright inside the center bowl.",
    ),
    ("3.1", "block"): (
        "Place the rectangular block flat inside the marked blue outline on the table.",
        "Align the held block's long edges with the blue outline and release it flat on the table.",
    ),
    ("3.1", "figurine"): (
        "Place the figurine upright on its stand with its red dot facing the drawer.",
        "Position and release the held figurine upright in the center of its base with its red dot facing the drawer.",
    ),
    ("3.2", "gripper"): (
        "Position the open gripper precisely above the marked blue cross on the table.",
        "Move the empty open gripper over the center of the blue cross and stop five centimeters above the tabletop.",
    ),
    ("3.3", "block"): (
        "Hold and align the rectangular block above the marked blue outline.",
        "Maintain grasp on the block five centimeters above the blue outline with its long edges aligned.",
    ),
    ("3.3", "tube"): (
        "Hold and align the tube upright directly above the marked rack hole.",
        "Position the held tube upright with its tip one centimeter above the marked rack hole.",
    ),
    ("3.4", "tube"): (
        "Insert the tube upright into the marked hole on the tube rack.",
        "Align and insert the held tube upright into the marked rack hole.",
    ),
    ("3.4", "charger"): (
        "Plug the charger into the marked socket on the power strip.",
        "Align and insert the held charger pins into the marked socket of the power strip.",
    ),
}


def format_spatial_prompt(case: dict, arm: str, mode: str | None = None) -> str:
    """Format Track II Spatial prompt in 3-line Full mode (default) or L1-only mode."""
    import os
    m = (mode or os.environ.get("DOJO_BENCH_PROMPT_MODE", "full")).strip().lower()
    atom = f"Atom Task: {arm} arm: {case['instruction']}"
    if m == "l1":
        return atom
    g_txt, s_txt = SPATIAL_FULL_PROMPTS[(case["item"], case["object"])]
    return f"Global Task: {g_txt}\nSub Task: {s_txt}\n{atom}"


def rollout(adapter,case,model,url,arm,observe,folder):
    import os
    from dojo_bench.sim_runtime.ee_chunk import native_policy_frame
    from dojo_bench.sim_runtime.ws_client import XPolicyLabClient, validate_actions
    from spatial.protocol import MODELS
    from spatial.official_policy import OFFICIAL
    from PIL import Image
    block = format_spatial_prompt(case, arm)
    digest=hashlib.sha256(block.encode()).hexdigest()
    client=XPolicyLabClient(url,evaluation_id="spatial-v1",trial_id=case["key"]+"--"+model,timeout_s=180)
    frames=[observe(0)]
    trace=[]
    heads={}
    try:
        official = OFFICIAL[model](client, case["task"], client.trial_id) if (model in OFFICIAL and os.environ.get("DOJO_BENCH_POLICY_PROTOCOL") != "stellarvla") else None
        cadence = official.replan if official else int(os.environ.get("STELLARVLA_REPLAN_STEPS", "16"))
        if not official:
            client.reset()
        for i in range(64):
            imgs,state,_,pixels=annotated_frame(adapter)
            if i==0 and MARKERS and pixels<8:
                raise ValueError("marker outside first policy frame")
            heads[i]=imgs["cam_head"].copy()
            if official:
                official.observe(i, imgs, state, block)
            if i%cadence==0:
                if i==0:
                    for cam,img in imgs.items():
                        Image.fromarray(img).save(folder/(cam+".png"))
                anchors=[dict(sim_frame=0,face_view=heads[0])] if i else []
                recent=[dict(sim_frame=j,face_view=heads[j]) for j in range(max(i-60,0),i,4)]
                obs=dict(vision=imgs,state=state,sim_frame=i,atom_index=0,
                         atom_memory_v1=dict(version=1,atom_index=0 if i else None,recent=recent,atoms=anchors),
                         benchmark_task_block=block,benchmark_seed=42+i)
                if official:
                    actions,proof=official.infer(imgs,state,block)
                else:
                    result=client.request("infer",{"observation":obs},step=i)["payload"]
                    proof=result["stellarvla_benchmark"]
                    if proof!=dict(checkpoint=MODELS[model],commit="ca15093",task_block_sha256=digest,seed=42+i):
                        raise ValueError("checkpoint, prompt or seed mismatch")
                    actions=validate_actions(result["actions"],minimum=32)
                if not official and len(actions)!=32:
                    raise ValueError("unexpected prediction horizon")
                trace.append(dict(step=i,proof=proof,rgb={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in imgs.items()},
                                  state={k:v.tolist() for k,v in state.items()},predicted_actions=actions))
            if not adapter._native_ee_action(actions[i%cadence]):
                raise ValueError("native environment ended before policy step "+str(i))
            frames.append(observe(i+1))
        if official:
            import subprocess
            heads[64] = annotated_frame(adapter)[0]["cam_head"]
            h,w = heads[0].shape[:2]
            subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                            "-s",f"{w}x{h}","-r","8","-i","pipe:0","-an","-c:v","libx264","-threads","1",
                            "-pix_fmt","yuv420p","-movflags","+faststart",str(folder/"head.mp4")],
                           input=b"".join(heads[i].tobytes() for i in range(65)),check=True)
        return frames,trace
    finally:
        client.close()
