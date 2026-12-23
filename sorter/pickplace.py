"""Shared survey / grasp planning / pick / drop for armfarm12 (used by loop.py and pick_once.py).

Safety built in:
  - targets must be fully in view (not touching the image edge) and low enough to be on the table
    (hands and held objects are rejected by height);
  - descents and lifts are straight-line motion-service moves; the planner sees table/walls/ceiling
    and the claw-tips box (real jaw tips, 70 mm below the gripper frame);
  - drop moves are joint moves (no planner), so every joint path is checked with fk_check first;
  - the caller wraps everything in arm.stop() on any error.
"""
import asyncio
import io
import struct

import numpy as np
from PIL import Image
from viam.proto.common import Pose, PoseInFrame
from viam.proto.component.arm import JointPositions
from viam.proto.service.motion import CollisionSpecification, Constraints, LinearConstraint
AllowedFrameCollisions = CollisionSpecification.AllowedFrameCollisions

import colour_check as cc
import fk_check
import grasp
import segment

OPEN = 600                    # 60 mm jaw opening (14:00; was 40 mm) so 40-50 mm wide parts fit
INSPECT_POS = 1
LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=5, orientation_tolerance_degs=2)])
# Thin flat parts (washers): tips must go ~1 mm above the table, inside claw-tips' 2 mm safety margin.
# Only for that descent/lift, the planner may let claw-tips touch the table; everything else is still checked.
THIN_TIP_Z = 1.0
THIN_MAX_TOP_Z = 7.0           # depth noise ~1-2 mm (more near the image edge); flat/lock washers read 1.4-5.8 mm
LINEAR_THIN = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=5, orientation_tolerance_degs=2)],
                          collision_specification=[CollisionSpecification(allows=[AllowedFrameCollisions(frame1="claw-tips", frame2="table")])])
EDGE_PX = 8
MAX_TOP_Z_LYING = 30.0        # mm above table
MAX_TOP_Z_STANDING = 120.0    # tall standing parts are allowed only if their mask is small (not a hand)
MAX_STANDING_MASK = 5000      # px; lag screws/big socket screws reach ~3400; the charger (6480) is also caught by width
MIN_PART_WIDTH = 5.0          # mm; thinner blobs are edges/shadows (Nov 14: charger edge read as a "part")
CLEAR_PX = 40                 # ~27 mm at home height: room for the wider-open jaws
MAX_GRIP_WIDTH = 50.0         # mm across; jaws open to 60 mm
STANDING_GRIP_BELOW_TOP = 10.0
HOME = [2.569, -36.495, -40.789, -0.542, 77.678, 0.278]
DROP = {   # joint angles (deg), recorded by teleop; checked with fk_check (clear of table/walls/ceiling)
    "box": [56.11, 40.68, -107.02, -4.21, 39.23, 10.87],
    "reject": [75.0, 6.78, -57.44, -18.88, 17.93, 27.56],
    "hold": None,              # not saved yet
}


MIN_STANDING_TOP_Z = 15.0     # a "standing" part lower than this is a flat round part (washer/nut)
MAX_IN_JAWS = 25.0            # mm of a standing part allowed between the jaws (Nov 14: screw jammed into the gripper)


def top_depth(depth, bbox, pct=5):
    """Depth (mm) of the nearest few percent of valid pixels in the item's box: its top surface.
    A single pixel at the centre can hit a socket hole or a specular head and read the table."""
    w, h, vals = depth
    x0, y0, x1, y1 = bbox
    v = [vals[y * w + x] for y in range(max(0, y0), min(h, y1)) for x in range(max(0, x0), min(w, x1)) if vals[y * w + x]]
    return float(np.percentile(v, pct)) if len(v) >= 10 else None


def top_pixel(depth, bbox, top_mm, band=6.0):
    """Mean pixel of the depth values within `band` mm of the item's top: where the top really is."""
    w, h, vals = depth
    x0, y0, x1, y1 = bbox
    pts = [(x, y) for y in range(max(0, y0), min(h, y1)) for x in range(max(0, x0), min(w, x1))
           if vals[y * w + x] and vals[y * w + x] <= top_mm + band]
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else (None, None)


def decode_depth(raw):
    w, h = struct.unpack(">QQ", raw[8:24])
    return w, h, struct.unpack(f">{w * h}H", raw[24:24 + 2 * w * h])


async def frame(cam):
    imgs, _ = await cam.get_images()
    img = Image.open(io.BytesIO(next(i for i in imgs if "jpeg" in str(i.mime_type)).data)).convert("RGB")
    depth = decode_depth(next(i for i in imgs if "dep" in str(i.mime_type)).data)
    return img, depth


async def wait_still(cam, diff_max=6.0, tries=20):
    """Two frames 0.3 s apart must match: nobody's hand moving, no item being placed or moved."""
    async def grey():
        imgs, _ = await cam.get_images(filter_source_names=["color"])   # colour only: depth is 600 KB per frame
        g = Image.open(io.BytesIO(next(i for i in imgs if "jpeg" in str(i.mime_type)).data)).convert("L")
        return np.asarray(g.resize((160, 120)), dtype=np.float32)
    for _ in range(tries):
        g1 = await grey()
        await asyncio.sleep(0.15)
        g2 = await grey()
        d = float(np.abs(g1 - g2).mean())
        if d < diff_max:
            return True
        print(f"    scene moving (diff {d:.1f}); waiting")
        await asyncio.sleep(1.0)
    return False


async def intrinsics(cam):
    ip = (await cam.get_properties()).intrinsic_parameters
    return {"fx": ip.focal_x_px, "fy": ip.focal_y_px, "cx": ip.center_x_px, "cy": ip.center_y_px}


MERGE_GAP_PX = 25             # ~17 mm: one object split by a shiny middle (standing screw near a corner); parts >= 3 cm apart stay separate


def merged_blobs(img):
    """segment.survey blobs, with boxes closer than MERGE_GAP_PX merged into one object."""
    boxes = [list(b["bbox"]) for b in segment.survey(img)]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] - MERGE_GAP_PX < b[2] and b[0] - MERGE_GAP_PX < a[2] and a[1] - MERGE_GAP_PX < b[3] and b[1] - MERGE_GAP_PX < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [{"bbox": tuple(b), "centroid": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)} for b in boxes]


async def survey(robot, img, depth, intr):
    """Items fully in view and on the table, each with mask pose, world grasp point and grasp height."""
    arr = np.asarray(img, dtype=np.float32)
    H, W = arr.shape[:2]
    table_depth = grasp.depth_at(depth, intr["cx"], intr["cy"], r=8) or 411.0
    items = []
    for it in merged_blobs(img):
        x0, y0, x1, y1 = it["bbox"]
        if x0 <= EDGE_PX or y0 <= EDGE_PX or x1 >= W - EDGE_PX or y1 >= H - EDGE_PX:
            continue
        col = cc.check(img, it["bbox"], arr)
        if not col["item"]:
            continue
        mp = grasp.mask_pose(img, it["bbox"], arr)
        if mp is None or mp["width_mm"] < MIN_PART_WIDTH:
            continue                                  # slivers (edges/shadows of other objects) are not parts
        zc = top_depth(depth, it["bbox"])            # nearest 5% of valid (aligned) depth over the item's box
        if zc is None:
            continue
        _, _, top_z = await grasp.pixel_to_world(robot, intr, mp["cx"], mp["cy"], zc)
        mp["standing"] = top_z > MIN_STANDING_TOP_Z   # decided by measured height, not outline shape
        mp["flat_round"] = (not mp["standing"]) and mp["aspect"] < 1.3
        if top_z > MAX_TOP_Z_STANDING:
            continue                                  # far above the table: a hand, an arm, a held object
        too_big = (mp["width_mm"] > MAX_GRIP_WIDTH or mp["length_mm"] > 120
                   or (mp["standing"] and mp["mask_px"] > MAX_STANDING_MASK))   # big foreign objects: logged, never picked
        if too_big:                                   # lying parts: judged by width across the shaft only
            # still and on the table but too big to grip: a foreign object. Score and log it, never pick it.
            tu, tv = mp["cx"], mp["cy"]
            wx, wy, _ = await grasp.pixel_to_world(robot, intr, tu, tv, table_depth)
            mp["nopick"] = "too big to grip"
            items.append(dict(it, mp=mp, colour=col, wx=wx, wy=wy, top_z=top_z, psi=0.0, grasp_z=None))
            continue
        if mp["standing"]:
            tu, tv = top_pixel(depth, it["bbox"], zc)  # centre of the highest pixels = the part's top
            wx, wy, _ = await grasp.pixel_to_world(robot, intr, tu, tv, zc)
            tip_z = max(top_z - STANDING_GRIP_BELOW_TOP, grasp.GRASP_TIP_Z)
            if top_z - tip_z > MAX_IN_JAWS:
                continue
        else:
            if top_z > MAX_TOP_Z_LYING:
                continue
            wx, wy, _ = await grasp.pixel_to_world(robot, intr, mp["cx"], mp["cy"], table_depth)
            tip_z = grasp.GRASP_TIP_Z
            if mp["flat_round"] and top_z <= THIN_MAX_TOP_Z:
                tip_z = THIN_TIP_Z                    # washer: tips ~1 mm above the table
                mp["thin"] = True
        psi = await grasp.image_dir_in_world(robot, intr, mp["cx"], mp["cy"], mp["angle_img"], table_depth)
        items.append(dict(it, mp=mp, colour=col, wx=wx, wy=wy, top_z=top_z, psi=psi,
                          grasp_z=tip_z + grasp.CLAW_BELOW_GRIPPER))
    # clearance: never send the open jaws down next to another object (logged, but not picked)
    blobs = [b["bbox"] for b in merged_blobs(img)]
    for it in items:
        if it["mp"].get("nopick"):
            continue
        x0, y0, x1, y1 = it["bbox"]
        X0, Y0, X1, Y1 = x0 - CLEAR_PX, y0 - CLEAR_PX, x1 + CLEAR_PX, y1 + CLEAR_PX
        for b in blobs:
            if b == it["bbox"]:
                continue
            if b[0] < X1 and b[2] > X0 and b[1] < Y1 and b[3] > Y0:
                it["mp"]["nopick"] = "too close to another object"
                break
    return items, table_depth


async def jaw_dir(robot, intr, table_depth):
    return await grasp.image_dir_in_world(robot, intr, intr["cx"], intr["cy"], 0.0, table_depth)


def gripper_theta(home_theta, item, jaw):
    m = item["mp"]
    if m["standing"] and m["aspect"] < 1.2:
        return home_theta                                    # round from above: any yaw works
    return home_theta - grasp.wrap90((item["psi"] + 90.0) - jaw)


LOWEST_TIP_Z = 1.0            # mm above the table: the lowest any retry may put the jaw tips


async def pick(motion, gripper, item, theta, mark=print, lower_mm=0.0):
    """Approach, descend, grab, lift. Returns True if the gripper is holding something after the lift.
    lower_mm: retries go this much below the planned grasp height (never below LOWEST_TIP_Z)."""
    gz = max(item["grasp_z"] - lower_mm, LOWEST_TIP_Z + grasp.CLAW_BELOW_GRIPPER)
    def pose(z):
        return PoseInFrame(reference_frame="world", pose=Pose(x=item["wx"], y=item["wy"], z=z, o_x=0, o_y=0, o_z=-1, theta=theta))
    up = item["grasp_z"] + grasp.APPROACH_ABOVE
    # inside claw-tips' 2 mm margin above the table, allow claw-tips/table for the descent and lift only
    low = LINEAR_THIN if (item["mp"].get("thin") or gz - grasp.CLAW_BELOW_GRIPPER < 3.0) else LINEAR
    item = dict(item, grasp_z=gz)
    await gripper.do_command({"set": OPEN});                              mark("open")
    await motion.move("gripper", pose(up));                               mark("approach")
    await motion.move("gripper", pose(item["grasp_z"]), constraints=low); mark("descend")
    await gripper.grab();                                                  mark("grab")
    held = (await gripper.is_holding_something()).is_holding_something
    if not held:
        await gripper.do_command({"set": OPEN})
        await motion.move("gripper", pose(up), constraints=low);          mark("lift (empty)")
        return False
    await motion.move("gripper", pose(up), constraints=low);              mark("lift")
    return (await gripper.is_holding_something()).is_holding_something


def checked_joint_path(points):
    """Raise if any sample of the joint-space path brings the gripper into the table/walls/ceiling."""
    for q in fk_check.path(points, steps=30):
        _, _, issues = fk_check.check(q)
        if issues:
            raise RuntimeError(f"joint path blocked: {issues[0]}")


async def drop(arm, gripper, where, mark=print):
    """One continuous joint trajectory: (from the lift pose) home height -> base turned -> into the
    drop pose; open; one continuous trajectory back out to home. Every path is FK-checked first."""
    target = DROP[where]
    if target is None:
        raise RuntimeError(f"no '{where}' drop pose saved")
    now = list((await arm.get_joint_positions()).values)
    via = list(HOME); via[0] = target[0]
    checked_joint_path([now, HOME, via, target])
    checked_joint_path([target, via, HOME])
    jp = lambda qs: [JointPositions(values=q) for q in qs]
    await arm.move_through_joint_positions(jp([HOME, via, target]));     mark(f"carry to {where} (one motion)")
    await gripper.do_command({"set": OPEN});                              mark("release")
    await arm.move_through_joint_positions(jp([via, HOME]));              mark("back home (one motion)")
    await gripper.do_command({"set": INSPECT_POS});                       mark("gripper to inspect")


async def recover_home(arm, gripper, mark=print):
    """After a dropped connection: from wherever the arm is, go up to home height with the base as it is,
    then home. FK-checked. Leaves the gripper as it is if holding (it opens only at a box)."""
    now = list((await arm.get_joint_positions()).values)
    via = list(HOME); via[0] = now[0]
    checked_joint_path([now, via, HOME])
    await arm.move_through_joint_positions([JointPositions(values=q) for q in (via, HOME)]); mark("recovered to home")
