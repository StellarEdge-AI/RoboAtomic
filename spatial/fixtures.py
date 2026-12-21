"""Native target binding, preparation and task-frame observations for object trials."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from spatial.geometry import charger_blade_margin
from spatial.native import FRONT_DOTS,blue_cross_goal,drive,marker,refine_position,tcp,write

OBJECT_LABEL={"pen_holder":"pen_holder","dustpan":"broom_shovel","block":"block3",
              "figurine":"garage","bowl":"bowl2","tube":"tube1","charger":"charger"}
SUPPORT_LABEL={"bowl":"bowl0","figurine":"cube_cushion","tube":"test_tube_slot","charger":"socket"}
ROOT=Path(os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo"))/"Assets/Object/RoboDojo"


def install_contact_reporters(kind):
    """Configure reporting on native actors at spawn; no change to collision response."""
    from dojo_bench.sim_runtime import robodojo_adapter as robot_worker
    original=robot_worker.create_environment
    def create(*args,**kwargs):
        from env.scene_manager.scene_manager import SceneManager
        from pxr import PhysxSchema,UsdPhysics
        import carb
        import omni.usd
        reload_scene=SceneManager.reload_env_scene
        def reload(self,*a,**kw):
            output=reload_scene(self,*a,**kw)
            carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
            for prim in omni.usd.get_context().get_stage().Traverse():
                path=str(prim.GetPath())
                if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                root_actor="/rigid/" in path and path.split("/rigid/",1)[1].count("/")==1
                if kind=="charger":
                    # The socket contains nested rigid actors and is only a
                    # filter. Instrument the charger and two sensing fingers.
                    root_actor=root_actor and "/rigid/charger/" in path
                if root_actor or path.endswith(("/link7","/link8")):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0)
            return output
        SceneManager.reload_env_scene=reload
        return original(*args,**kwargs)
    robot_worker.create_environment=create


def physical_contacts(adapter,target,arm,support):
    from isaacsim.core.api.sensors.rigid_contact_view import RigidContactView
    from pxr import UsdPhysics
    import omni.usd
    stage=omni.usd.get_context().get_stage()
    manager=adapter.env.scene_manager.layout_manager
    body=manager.get_scene_object(0,target).prim_path
    robot="robot0" if arm=="left" else "robot1"
    fingers=[f"/World/envs/env_0/{robot}/link{i}" for i in (7,8)]
    if support is None:
        table=manager.tables[0][0]
        support_paths=[str(p.GetPath()) for p in stage.Traverse()
                       if table in str(p.GetPath()).split("/") and p.HasAPI(UsdPhysics.CollisionAPI)]
    else:
        obj=manager.get_scene_object(0,support)
        prim=stage.GetPrimAtPath(obj.prim_path)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            support_paths=[str(prim.GetPath())]
        else:
            support_paths=[str(p.GetPath()) for p in stage.Traverse()
                           if str(p.GetPath()).startswith(str(prim.GetPath())+"/") and p.HasAPI(UsdPhysics.CollisionAPI)]
    if not support_paths:
        raise ValueError("support collider not bound")
    def view(sensor,filters):
        v=RigidContactView(prim_paths_expr=[sensor],filter_paths_expr=[[x] for x in filters],
                           prepare_contact_sensors=False,disable_stablization=False,max_contact_count=512)
        v.initialize(physics_sim_view=adapter.env.sim.sim.physics_sim_view)
        if v.num_shapes<1 or v.num_filters!=len(filters):
            raise ValueError("contact view failed to bind: "+sensor)
        return v
    views=[view(f,[body]) for f in fingers]+[view(body,support_paths)]
    def read():
        counts=[]
        for v in views:
            forces,points,normals,separations,number,starts=v.get_contact_force_data(dt=1.0)
            if hasattr(number,"numpy"):
                number=number.cpu().numpy() if hasattr(number,"cpu") else number.numpy()
            counts.append(int(np.asarray(number).sum()))
        return counts
    return read


def binding(objects,label,category=None):
    found=[o for o in objects if o["name"]==label]
    if not found and category:
        found=[o for o in objects if o["category"]==category]
    if len(found)!=1:
        raise ValueError("ambiguous or absent scene binding: "+label)
    return found[0]


def metadata(o):
    return json.loads((ROOT/o["type"].capitalize()/o["category"]/f"{int(o['model_id']):05d}"/"metadata.json").read_bytes())


def pose_of(manager,name):
    from dojo_bench.sim_runtime.native_env import host_array
    p,q=manager.get_instance_pose(env_idx=0,inst_name=name)
    q=np.asarray(host_array(q)).reshape(4)
    return np.asarray(host_array(p)).reshape(3),Rotation.from_quat(q[[1,2,3,0]])


def mark_outline(center,half):
    for sign in (-1,1):
        marker("Long"+str(sign+1),center+[0,sign*half[1],0],[2*half[0],.003,.001])
        marker("Short"+str(sign+1),center+[sign*half[0],0,0],[.003,2*half[1],.001])


@contextmanager
def support_during_closure(obj, enabled):
    """Hold against gravity during fixture assembly, then restore native dynamics."""
    if not enabled:
        yield
        return
    view=obj._rigid_prim_view
    if not view.is_physics_handle_valid() or view.count!=1:
        raise ValueError("fixture gravity must bind one live rigid actor")
    def disabled():
        return bool(view._physics_view.get_disable_gravities().reshape(-1)[0].item())
    if disabled():
        raise ValueError("target gravity disabled at native reset")
    view.disable_gravities()
    try:
        if not disabled():
            raise ValueError("could not support target while closing")
        yield
    finally:
        view.enable_gravities()
        if disabled():
            raise ValueError("target gravity was not restored before handoff")


def object_trial(a,scene,case):
    kind,item=case["object"],case["item"]
    manager=a.env.scene_manager.layout_manager
    objects=scene.objects([])
    o=binding(objects,OBJECT_LABEL[kind])
    support=binding(objects,SUPPORT_LABEL[kind],SUPPORT_LABEL[kind]) if kind in SUPPORT_LABEL else None
    if kind=="bowl":
        bowls=sorted([b for b in objects if b["category"]=="bowl"],key=lambda b:b["centroid_m"][0])
        if len(bowls)!=3:
            raise ValueError("center bowl not uniquely defined")
        support=bowls[1]
        if o["inst"]==support["inst"]:
            o=bowls[2]
    target=o["inst"]
    name=support["inst"] if support else None
    write(a.spatial_evidence/"binding.json",dict(target=o,support=support or scene.table([]),
                                                  layout=case["layout"],task=case["task"]))
    low=np.array(o["bbox_local_min_m"]);high=np.array(o["bbox_local_max_m"])
    centre=(low+high)/2
    up=Rotation.identity()
    grasp=centre.copy()
    point=centre.copy()
    point[2]=low[2]
    if kind=="tube":
        up=Rotation.from_euler("x",90,degrees=True)
        point=np.zeros(3)
    elif kind=="charger":
        if int(o["model_id"])!=0 or int(support["model_id"])!=0:
            raise ValueError("unmeasured charger or socket mesh")
        up=Rotation.from_euler("x",90,degrees=True)
        point=np.array([0,-.015188,0])
    elif kind=="pen_holder":
        grasp=np.array([centre[0],centre[1],high[2]*0.78])
    elif kind=="dustpan":
        # Open edge at the broad end opposite the tapered handle.
        # The straight handle spans x=-14.9..14.7, z=11.6..23.7 mm here.
        grasp=np.array([-.0001,.10064,.01765])
        up=Rotation.from_euler("z",0,degrees=True)
    elif kind=="bowl":
        grasp=np.array([high[0]*.92,high[0]*.13,high[2]*.70])
    elif kind=="figurine":
        # The forward reference is explicitly marked on the asset for this protocol.
        def front_dot():
            current,orientation=pose_of(manager,target)
            return current+orientation.apply([high[0],centre[1],centre[2]])
        FRONT_DOTS.append(front_dot)
    elif kind=="block":
        if high[0]-low[0]<1.4*(high[1]-low[1]):
            raise ValueError("native block lacks a distinct long axis")
    if support:
        sp,sr=pose_of(manager,name)
        if kind in ("tube","charger"):
            seats=metadata(support)["passive"]["support"]
            loc=np.array([-.072,-.018,.030]) if kind=="tube" else np.array([.04357,.00640,.0202])
            surface=sp+sr.apply(loc)
            # Mark the specified entry without filling the opening.
            marker("PortMarker",surface+sr.apply([0,.018,.001]),[.012,.004,.001])
        else:
            surface=np.array([*support["centroid_m"][:2],support["top_z_m"]])
        if kind=="figurine":
            drawer=binding(objects,"drawer","drawer")
            direction=np.array(drawer["centroid_m"][:2])-surface[:2]
            up=Rotation.from_euler("z",math.atan2(direction[1],direction[0]))
    else:
        surface=blue_cross_goal(a,scene,case["layout"],relocated=target)-[0,0,.05]
        if kind in ("block","dustpan"):
            mark_outline(surface+[0,0,.001],(high-low)[:2]/2+.012)
    height=.05 if item=="3.3" and kind=="block" else .01 if item=="3.3" else 0
    socket_frame=kind in ("tube","charger")
    goal=surface+(sr.apply([0,0,height]) if socket_frame else np.array([0,0,height]))
    if kind=="bowl":
        goal[2]-=.01
    arm="left" if goal[0]<.06 else "right"
    if kind=="bowl":
        arm="left" if goal[0]<0 else "right"
        hand,_=tcp(a,arm)
        radial=hand[:2]-goal[:2]
        azimuth=Rotation.from_euler("z",math.atan2(radial[1],radial[0]))
        grasp=azimuth.apply(grasp)
    if case["level"]=="offset_rotated":
        start_rot=Rotation.from_euler("z",20,degrees=True)*Rotation.from_euler("x",12,degrees=True)*up
    else:
        start_rot=up
    if kind in ("tube","charger"):
        start_rot=sr*start_rot
    shift={"near":[.004,0,.020],"offset":[.035,-.012,.035],"offset_rotated":[-.030,.022,.040]}[case["level"]]
    desired=goal+(sr.apply(shift) if socket_frame else np.asarray(shift))
    # Set the hand first, then position the free rigid body for physical capture.
    # The object is never reset or actuated after the preparation window.
    hand_goal=desired+start_rot.apply(grasp-point)
    if kind in ("dustpan","charger"):
        arm="left" if hand_goal[0]<0 else "right"
    correction=np.zeros(3)
    wrist_goal=None
    if kind in ("block","pen_holder"):
        wrist_goal=start_rot*Rotation.from_euler("y",90,degrees=True)
    if kind in ("bowl","dustpan"):
        wrist_goal=start_rot*Rotation.from_euler("z",90,degrees=True)*Rotation.from_euler("y",90,degrees=True)
    if kind=="bowl":
        wrist_goal=start_rot*azimuth*Rotation.from_quat([-.245834,.436975,.691803,.519641])
    if kind=="charger":
        wrist_goal=start_rot*Rotation.from_matrix([[0,0,-1],[-1,0,0],[0,1,0]])
    obj=manager.get_scene_object(0,target)
    import torch
    _zero=torch.zeros(3,dtype=torch.float32,device=a.env.sim.sim.device)
    _park=torch.tensor([0.0,0.6,1.6],dtype=torch.float32,device=a.env.sim.sim.device)
    _park_q=torch.tensor([1.,0.,0.,0.],dtype=torch.float32,device=a.env.sim.sim.device)
    with support_during_closure(obj, True):
        obj.set_world_pose(position=_park,orientation=_park_q)
        obj.set_linear_velocity(_zero); obj.set_angular_velocity(_zero)
        for attempt in range(6):
            pos,rot=tcp(a,arm)
            if np.linalg.norm(hand_goal-pos)<.006:
                break
            try:
                drive(a,arm,hand_goal-pos+correction,rotate=wrist_goal*rot.inv() if wrist_goal is not None else None,
                      free_rotation=wrist_goal is None)
            except ValueError as err:
                if not str(err).startswith("preparation TCP outside reachable workspace"):
                    raise
                break
            actual,_=tcp(a,arm)
            if attempt>=1:
                correction=np.clip(correction+.6*(hand_goal-actual),-.035,.035)
        hand,_=tcp(a,arm)
        if np.linalg.norm(hand-hand_goal)>.012:
            refine_position(a,arm,hand_goal,wrist_goal)
            hand,_=tcp(a,arm)
        if np.linalg.norm(hand-hand_goal)>.012:
            raise ValueError(f"unreachable held-object start: actual={hand}, desired={hand_goal}")
    sensor=physical_contacts(a,target,arm,name)
    p=hand-start_rot.apply(grasp)
    q=start_rot.as_quat()[[3,0,1,2]]
    import torch
    zero=torch.zeros(3,dtype=torch.float32,device=a.env.sim.sim.device)
    state=a.state()["arms"]
    def close_row(width):
        return [v for s in ("left","right") for v in [*state[s]["q_rad"],width if s==arm else 1.0]]
    samples=[]
    with support_during_closure(obj,kind in ("bowl","dustpan","charger","pen_holder","figurine")):
        for width in np.linspace(.85,0,10):
            obj.set_world_pose(position=p,orientation=q)
            obj.set_linear_velocity(zero)
            obj.set_angular_velocity(zero)
            if not a._native_action(close_row(width)):
                raise ValueError("native preparation interrupted")
            if len(samples)==0 or width==0:
                actual,orient=pose_of(manager,target)
                ref,wr=tcp(a,arm)
                samples.append(dict(jaw=float(width),target=actual.tolist(),tcp=ref.tolist(),contacts=sensor(),
                                    measured_grasp_local=orient.inv().apply(ref-actual).tolist(),
                                    wrist_in_object=(orient.inv()*wr).as_quat().tolist()))
    held=[]
    for _ in range(10):
        if not a._native_action(close_row(0)):
            raise ValueError("native hold interrupted")
        held.append(sensor())
    for _unload_try in range(2):
        if not (kind in ("dustpan","bowl","pen_holder","figurine") and held[-1][0] and held[-1][1] and held[-1][2]):
            break
        # Unload a rim or handle that still touches its support. Preserve the
        # same measured start tolerance and repeat the complete free hold.
        from dojo_bench.sim_runtime.ee_chunk import native_policy_frame
        _,native_state,_=native_policy_frame(a.native_policy_observation())
        commands={k:v.tolist() for k,v in native_state.items()}
        commands[arm+"_ee_pose"][2]+=.008
        commands[arm+"_ee_joint_state"]=[0.]
        for _ in range(5):
            if not a._native_ee_action(commands):raise ValueError("unload preparation interrupted")
        state=a.state()["arms"]
        for _ in range(10):
            if not a._native_action(close_row(0)):raise ValueError("free hold interrupted")
            held.append(sensor())
    write(a.spatial_evidence/"preparation.json",dict(arm=arm,grasp_local=grasp.tolist(),requested_target=p.tolist(),
          requested_tcp=hand_goal.tolist(),closure=samples,hold_contacts=held))
    if not all(c[0] and c[1] and not c[2] for c in held[-8:]):
        raise ValueError(f"handoff needs eight held off-support samples: {held[-8:]}")
    def observe(i):
        pos,rotation=pose_of(manager,target)
        if support and kind in ("tube","charger"):
            base,frame=pose_of(manager,name)
            origin=base+frame.apply(loc)+frame.apply([0,0,height])
        else:
            origin,frame=goal,Rotation.identity()
        delta=1000*frame.inv().apply(pos+rotation.apply(point)-origin)
        target_up=up.inv().apply([0,0,1])
        vertical=frame.inv().apply(rotation.apply(target_up))
        tilt=math.degrees(math.acos(np.clip(vertical[2],-1,1)))
        yaw=0.
        if kind in ("block","dustpan","figurine","charger"):
            direction=rotation.apply([1,0,0])
            reference=(frame*up).apply([1,0,0])
            angle=abs(math.degrees(math.atan2(direction[1],direction[0])-math.atan2(reference[1],reference[0])))
            period=180 if kind in ("block","charger") else 360
            yaw=abs((angle+period/2)%period-period/2)
        c=sensor()
        xy=np.linalg.norm(delta[:2])
        region=xy<=15
        if kind in ("dustpan","block"):
            corners=np.array([[x,y,low[2]] for x in [low[0],high[0]] for y in [low[1],high[1]]])
            region=bool(np.all(abs((pos+rotation.apply(corners)-goal)[:,:2])<=(high-low)[:2]/2+.012))
        if kind=="bowl":
            region=region and delta[2]<10
        if kind=="figurine":
            corners=np.array([[x,y,low[2]] for x in [low[0],high[0]] for y in [low[1],high[1]]])
            projected=sr.inv().apply(pos+rotation.apply(corners)-sp)[:,:2]
            region=bool(region and np.all(projected>=np.asarray(support["bbox_local_min_m"])[:2])
                        and np.all(projected<=np.asarray(support["bbox_local_max_m"])[:2]))
        obs=dict(step=i,x_mm=float(delta[0]),y_mm=float(delta[1]),z_mm=float(delta[2]),tilt_deg=tilt,
                 yaw_error_deg=yaw,held=bool(c[0] and c[1]),detached=not(c[0] or c[1]),
                 supported=bool(c[2]),region=bool(region),open=False,contacts=c)
        obs.update(target_world_m=pos.tolist(),target_quaternion_xyzw=rotation.as_quat().tolist(),
                   reference_world_m=np.asarray(origin).tolist())
        if item=="3.4" and kind=="tube":
            obs.update(engaged=bool(c[2]),envelope_mm=float(xy+shaft+max(0,-delta[2])*np.linalg.norm(vertical[:2])))
        elif item=="3.4":
            obs.update(engaged=bool(c[2]),blade_margin_mm=charger_blade_margin(pos,rotation,base,frame))
        return obs
    params={}
    if item=="3.4":
        if kind=="tube":
            # Verified left-end rack geometry, frozen tube-insert calibration.
            shaft,clearance=13.971,14.912
            params=dict(shaft_radius_mm=shaft,clearance_mm=clearance,depth_range_mm=[15,55])
        else:
            params=dict(two_blades=True,depth_range_mm=[7,14])
    initial=observe(0)
    def start_error(observation):
        return np.linalg.norm(np.array([observation[k] for k in ("x_mm","y_mm","z_mm")])-1000*np.array(shift))
    if 12<start_error(initial)<80 and kind in ("bowl","charger","figurine","pen_holder","dustpan"):
        from dojo_bench.sim_runtime.ee_chunk import native_policy_frame
        for _ in range(25):
            pos,rotation=pose_of(manager,target)
            delta=desired-(pos+rotation.apply(point))
            if np.linalg.norm(delta)<.002:break
            delta*=min(1.,.006/np.linalg.norm(delta))
            _,measured,_=native_policy_frame(a.native_policy_observation())
            row={k:v.tolist() for k,v in measured.items()}
            row[arm+"_ee_pose"][:3]=(np.asarray(row[arm+"_ee_pose"][:3])+delta).tolist()
            row[arm+"_ee_joint_state"]=[0.]
            if not a._native_ee_action(row):
                raise ValueError("centering held target interrupted")
            contacts=sensor()
            if not (contacts[0] and contacts[1] and not contacts[2]):
                raise ValueError("centering lost unsupported bilateral grasp")
        state=a.state()["arms"]
        for _ in range(8):
            if not a._native_action(close_row(0)):raise ValueError("centering hold interrupted")
            contacts=sensor()
            if not (contacts[0] and contacts[1] and not contacts[2]):
                raise ValueError("centered target did not retain its grasp")
        initial=observe(0)
    if start_error(initial)>12:
        raise ValueError("free object moved beyond 12 mm handoff tolerance")
    return arm,goal.tolist(),observe,params
