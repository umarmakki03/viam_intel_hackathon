"""2D grasp pose per item + a scripted pick plan (printed, never executed here).

From one home-pose frame: for each surveyed item
  - mask (ring-normalised, same as colour_check), centre, long-axis angle from the mask's second
    moments (equivalent to a minimum-area rotated rectangle's orientation for bar-like parts),
    length/width in mm, and standing-vs-lying from the mask shape;
  - the item centre in world coordinates via depth + the robot's own TransformPose (cam -> world);
  - the gripper yaw that puts the jaw closing direction across the item's long axis.

Jaws close along the camera's image x axis (the two jaw tips sit side by side at the bottom of the
frame), and the camera rotates with the gripper.
"""
import math

import numpy as np
from viam.proto.common import Pose, PoseInFrame

import colour_check as cc

MM_PER_PX_AT_TABLE = 411.0 / 604.35     # ~0.68 mm/px at home-pose height
STAND_MAX_ASPECT = 1.6                   # top view of a standing bolt is round-ish
CLAW_BELOW_GRIPPER = 70.0                # MEASURED Nov 14 with a ruler at gripper z 85.2: tips 15 mm above table (model box says 50)
GRASP_TIP_Z = 3.0                        # jaw tips this far above the table for a lying part
APPROACH_ABOVE = 100.0                   # approach/lift height of the gripper frame above grasp
# Camera x/y calibration error, measured Nov 14 at the first pick test (pin landed ~15-24 mm off the
# jaw midline, along the jaw axis): add this to world x/y computed from a home-pose frame.
# Only the component along the jaw axis (world ~93.5 deg) is measured; along the other axis is unknown.
CAM_WORLD_CORRECTION = (-1.1, 18.0)


def mask_pose(img, bbox, arr=None):
    """Centre (px), long-axis angle (deg, image coords, 0 = +x/right, 90 = +y/down), size (mm), standing."""
    a = np.asarray(img, dtype=np.float32) if arr is None else arr
    H, W = a.shape[:2]
    box = (max(0, bbox[0] - cc.PAD), max(0, bbox[1] - cc.PAD), min(W, bbox[2] + cc.PAD), min(H, bbox[3] + cc.PAD))
    x0, y0, x1, y1 = box
    table = cc._ring_colour(a, box, W, H)
    m = np.abs(a[y0:y1, x0:x1].mean(axis=2) - table.mean()) > cc.OBJ_DIFF
    ys, xs = np.nonzero(m)
    if len(xs) < cc.MIN_MASK:
        return None
    xs = xs + x0
    ys = ys + y0
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    angle = math.degrees(math.atan2(major[1], major[0])) % 180.0
    # extent along/across the major axis (rotated rectangle of the mask)
    u = (xs - cx) * major[0] + (ys - cy) * major[1]
    v = -(xs - cx) * major[1] + (ys - cy) * major[0]
    length_px = u.max() - u.min() + 1
    width_px = 2 * np.percentile(np.abs(v), 90) + 1        # across the shaft; robust to a few shadow/outlier pixels
    aspect = length_px / max(1.0, width_px)
    return {"cx": float(cx), "cy": float(cy), "angle_img": angle,
            "length_mm": length_px * MM_PER_PX_AT_TABLE, "width_mm": width_px * MM_PER_PX_AT_TABLE,
            "aspect": aspect, "standing": aspect < STAND_MAX_ASPECT, "mask_px": int(len(xs))}


def depth_at(depth, cx, cy, r=3):
    """Median valid depth (mm) in a small window, or None."""
    w, h, vals = depth
    xs = range(max(0, int(cx) - r), min(w, int(cx) + r + 1))
    ys = range(max(0, int(cy) - r), min(h, int(cy) + r + 1))
    v = [vals[y * w + x] for y in ys for x in xs if vals[y * w + x]]
    return float(np.median(v)) if v else None


_CAM_TF = {}   # cached cam->world affine (valid while the arm is at home-pose); key "home"


async def cache_cam_transform(robot):
    """Measure the cam->world transform once (4 TransformPose calls) so per-item conversions are local."""
    pts = {}
    for name, (x, y, z) in {"o": (0, 0, 400), "x": (100, 0, 400), "y": (0, 100, 400), "z": (0, 0, 500)}.items():
        p = await robot.transform_pose(PoseInFrame(reference_frame="cam", pose=Pose(x=x, y=y, z=z, o_z=1)), "world")
        pts[name] = np.array([p.pose.x, p.pose.y, p.pose.z])
    R = np.column_stack([(pts["x"] - pts["o"]) / 100, (pts["y"] - pts["o"]) / 100, (pts["z"] - pts["o"]) / 100])
    t = pts["o"] - R @ np.array([0, 0, 400])
    _CAM_TF["home"] = (R, t)


def clear_cam_transform():
    _CAM_TF.clear()


async def pixel_to_world(robot, intr, u, v, z_cam):
    """Back-project pixel (u, v) at depth z_cam (mm) into the cam frame and transform it to world."""
    X = (u - intr["cx"]) * z_cam / intr["fx"]
    Y = (v - intr["cy"]) * z_cam / intr["fy"]
    if "home" in _CAM_TF:
        R, t = _CAM_TF["home"]
        w = R @ np.array([X, Y, z_cam]) + t
        return w[0] + CAM_WORLD_CORRECTION[0], w[1] + CAM_WORLD_CORRECTION[1], w[2]
    p = await robot.transform_pose(PoseInFrame(reference_frame="cam", pose=Pose(x=X, y=Y, z=z_cam, o_z=1)), "world")
    return p.pose.x + CAM_WORLD_CORRECTION[0], p.pose.y + CAM_WORLD_CORRECTION[1], p.pose.z


async def image_dir_in_world(robot, intr, u, v, angle_img_deg, z_cam):
    """World-frame angle (deg, from +x toward +y) of an image-space direction at pixel (u, v)."""
    du, dv = math.cos(math.radians(angle_img_deg)) * 40, math.sin(math.radians(angle_img_deg)) * 40
    x0, y0, _ = await pixel_to_world(robot, intr, u - du, v - dv, z_cam)
    x1, y1, _ = await pixel_to_world(robot, intr, u + du, v + dv, z_cam)
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0


def wrap90(d):
    """Wrap an angle difference into (-90, 90]: the gripper is symmetric under 180 deg."""
    d = (d + 90.0) % 180.0 - 90.0
    return d if d != -90.0 else 90.0
