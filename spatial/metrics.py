"""Score measured, task-frame observations from handoff through 64 native actions."""
from math import isfinite, hypot

WINDOW = 8
STEPS = 64


def score(item, frames, *, shaft_radius_mm=None, clearance_mm=None, depth_range_mm=None, two_blades=False):
    if item not in ("3.1","3.2","3.3","3.4"):
        raise ValueError("unknown spatial item")
    if [f["step"] for f in frames] != list(range(STEPS+1)):
        raise ValueError("incomplete policy window")
    for f in frames:
        if not all(isfinite(f[k]) for k in ("x_mm","y_mm","z_mm","tilt_deg","yaw_error_deg")):
            raise ValueError("nonfinite geometry")
        if any(type(f[k]) is not bool for k in ("held","detached","supported","region","open")):
            raise ValueError("unobserved object or gripper state")
    if item!="3.2" and not frames[0]["held"]:
        raise ValueError("unheld handoff")
    if item=="3.2" and not frames[0]["open"]:
        raise ValueError("closed gripper at handoff")
    if item=="3.4" and (not depth_range_mm or (not two_blades and not 0<shaft_radius_mm<clearance_mm)):
        raise ValueError("missing physical insertion clearance")
    def errors(f):
        return dict(xy_mm=hypot(f["x_mm"],f["y_mm"]),height_mm=abs(f["z_mm"]),
                    tilt_deg=f["tilt_deg"],yaw_deg=f["yaw_error_deg"])
    def goal(f):
        e=errors(f)
        aligned=e["tilt_deg"]<=7.5 and e["yaw_deg"]<=10
        if item=="3.1":
            return e["xy_mm"]<=15 and aligned and f["region"] and f["supported"] and f["detached"]
        if item=="3.2":
            return e["xy_mm"]<=10 and e["height_mm"]<=10 and f["open"]
        if item=="3.3":
            return e["xy_mm"]<=10 and e["height_mm"]<=10 and aligned and f["held"]
        fits=f["blade_margin_mm"]>=0 if two_blades else f["envelope_mm"]<=clearance_mm
        return (depth_range_mm[0]<=-f["z_mm"]<=depth_range_mm[1] and aligned and f["held"]
                and f["region"] and f["engaged"] and fits)
    flags=[goal(f) for f in frames[1:]]
    hits=[i for i,ok in enumerate(flags,1) if ok]
    result=dict(terminal=all(flags[-WINDOW:]),ever=any(all(flags[i:i+WINDOW]) for i in range(STEPS-WINDOW+1)),
                first_entry=hits[0] if hits else None,final=errors(frames[-1]),
                min_distance_mm=min(hypot(f["x_mm"],f["y_mm"],f["z_mm"]) for f in frames[1:]))
    if item=="3.1":
        detached=next((i for i in range(1,len(frames)) if frames[i]["detached"]),None)
        support=next((i for i in range(detached or len(frames),len(frames))
                      if frames[i]["supported"] and frames[i]["detached"]),None)
        last_held=next((i for i in range((detached or len(frames))-1,-1,-1) if frames[i]["held"]),None)
        result.update(before_release=errors(frames[last_held]) if detached and last_held is not None else None,
                      first_support=errors(frames[support]) if support else None,
                      after_support=errors(frames[support+8]) if support and support+8<len(frames) else None)
    if item=="3.2":
        result.update(left_after_entry=any(not x for x in flags[hits[0]:]) if hits else None,
                      peak_distance_after_entry_mm=max(hypot(f["x_mm"],f["y_mm"],f["z_mm"])
                                                       for f in frames[hits[0]:]) if hits else None)
    if item=="3.4":
        result["max_depth_mm"]=max(0,max(-f["z_mm"] for f in frames[1:]))
    return result
