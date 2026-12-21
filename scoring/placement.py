"""Post-hoc diagnostics for rigid pick-and-place chains with two finger reporters."""
from collections import deque
from math import degrees, hypot

import numpy as np
from scipy.spatial.transform import Rotation


TASKS = ("stack_blocks_by_language", "put_bottles_into_dustbin", "arrange_largest_number")
WINDOW = 8


def rotation(pose):
    return Rotation.from_quat(pose["quaternion_xyzw"])


def local(pose, point):
    return rotation(pose).inv().apply(np.subtract(point, pose["centroid_m"]))


def stable_grasp(frames):
    """First complete window of bilateral, elevated, co-moving grasp observations."""
    window = deque(maxlen=WINDOW)
    start = frames[0]
    hand = slice(0, 3) if start["arm"] == "left" else slice(3, 6)
    for f in frames[1:]:
        first, second, on_destination = f["contact_counts"]
        obj = f["object_pose"]
        gain = obj["bottom_z_m"] - start["object_pose"]["bottom_z_m"]
        if not (first and second and not on_destination and gain >= .025):
            window.clear()
            continue
        window.append(local(obj, f["pair_pose"][hand]))
        if len(window) == WINDOW and max(np.linalg.norm(p - window[0]) for p in window) <= .010:
            return f["step"]
    return None


def relative_pose(f):
    obj, dest = f["object_pose"], f["destination_pose"]
    return local(dest, obj["centroid_m"]), rotation(dest).inv() * rotation(obj)


def placement_episode(record):
    frames = record["frames"]
    task = record["task"]
    if task not in TASKS or record["status"] != "scored":
        raise ValueError("expected a completed pick-and-place trace")
    if [f["step"] for f in frames] != list(range(record["steps"] + 1)) or len(frames) < 2:
        raise ValueError("incomplete trace")
    grasp = stable_grasp(frames)
    out = dict(success=record["success"], grasp_step=grasp, detachment=None, settling=None)
    if grasp is None:
        return out
    release = next((f for f in frames[grasp + 1:] if not any(f["contact_counts"][:2])), None)
    if release is None:
        return out
    step = release["step"]
    p, orient = relative_pose(release)
    # No upright pose is requested for a bottle dropped into the bin. Cubes can
    # rest on any face; for a digit the thin local z-axis is its face normal.
    axes = np.abs(orient.as_matrix()[2])
    normal = max(axes) if task == "stack_blocks_by_language" else axes[2]
    tilt = None if task == "put_bottles_into_dustbin" else degrees(np.arccos(np.clip(normal, 0, 1)))
    dest0 = frames[0]["destination_pose"]["centroid_m"]
    dest1 = release["destination_pose"]["centroid_m"]
    out["detachment"] = dict(step=step, open=release["jaw_m"] >= .055,
                             x_mm=1000*p[0], y_mm=1000*p[1], xy_mm=1000*hypot(*p[:2]), face_tilt_deg=tilt,
                             support_motion_mm=1000*np.linalg.norm(np.subtract(dest1, dest0)))
    # Follow the first detachment only. A later regrasp starts a different attempt.
    for i in range(step, len(frames)):
        fingers = frames[i]["contact_counts"]
        if any(fingers[:2]):
            return out
        if fingers[2]:
            break
    else:
        return out
    tail = frames[i:i + WINDOW]
    if len(tail) == WINDOW and all(f["contact_counts"][2] and not any(f["contact_counts"][:2]) for f in tail):
        positions, rotations = zip(*(relative_pose(f) for f in tail))
        out["settling"] = dict(first_support_step=i, samples=WINDOW,
            peak_drift_mm=1000*max(np.linalg.norm(p - positions[0]) for p in positions),
            peak_rotation_deg=max(degrees((rotations[0].inv() * q).magnitude()) for q in rotations))
    return out
