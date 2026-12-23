#!/usr/bin/env python3
"""Underside check: tip the gripper so it points sideways at overview-cam, turn the wrist, look for blue.

The jaws normally point down, so a held part's underside faces the table. Pointing the tool horizontally
(toward world -y) turns that underside toward a camera placed on that side.

    .venv/bin/python show_check.py aim        # empty gripper: go to SHOW, hold 20 s for camera aiming,
                                              # frames at 0/-60/+60, save baseline, back home  (MOVES THE ARM)
"""
import asyncio
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gripper import Gripper
from viam.proto.common import Pose, PoseInFrame
from viam.proto.component.arm import JointPositions
from viam.services.motion import MotionClient

import pickplace as pp

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_POSE = dict(x=300.0, y=-150.0, z=300.0, o_x=0.0, o_y=-1.0, o_z=0.0, theta=0.0)   # tool horizontal, toward -y
ROT = [0.0, -60.0, 60.0]
STATE = os.path.join(HERE, "show_state.json")      # SHOW joints + baseline blue counts (written by `aim`)
OUT = os.path.join(HERE, "snaps", "show")
BLUE_MARGIN = 150                                  # blue pixels above the empty-gripper baseline that mean tape


def blue_pixels(img):
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    hsv = np.asarray(img.convert("HSV"), dtype=np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return int(((h >= 130) & (h <= 185) & (s >= 120) & (v >= 40) & (a[..., 2] - a[..., 0] >= 50)).sum())


async def frame(cam):
    imgs, _ = await cam.get_images()
    return Image.open(io.BytesIO(imgs[0].data)).convert("RGB")


async def go_show(arm, motion):
    """First time: plan to SHOW with the motion service (obstacle-checked) and remember the joints.
    Later: joint move to the remembered joints (FK-checked)."""
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if "joints" in st:
        now = list((await arm.get_joint_positions()).values)
        pp.checked_joint_path([now, pp.HOME, st["joints"]])
        await arm.move_through_joint_positions([JointPositions(values=q) for q in (pp.HOME, st["joints"])])
        return st["joints"]
    await motion.move("gripper", PoseInFrame(reference_frame="world", pose=Pose(**SHOW_POSE)))
    j = list((await arm.get_joint_positions()).values)
    st["joints"] = j
    json.dump(st, open(STATE, "w"), indent=1)
    return j


async def look(arm, cam, show_joints, tag):
    """At SHOW: frames at each wrist angle. Returns blue counts per angle (None if a frame failed)."""
    os.makedirs(OUT, exist_ok=True)
    counts = []
    for k, off in enumerate(ROT):
        q = list(show_joints); q[5] = show_joints[5] + off
        if k:
            await arm.move_to_joint_positions(JointPositions(values=q))
            await asyncio.sleep(0.2)
        try:
            img = await frame(cam)
            counts.append(blue_pixels(img))
            img.save(os.path.join(OUT, f"{time.strftime('%H%M%S')}_{tag}_rot{int(off):+d}.jpg"))
        except Exception as e:
            print(f"    overview-cam frame failed ({type(e).__name__})")
            counts.append(None)
    return counts


def tape_seen(counts):
    """True if any angle shows clearly more blue than the empty-gripper baseline at that angle."""
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    base = st.get("baseline")
    if not base:
        return None
    hits = [c - b for c, b in zip(counts, base) if c is not None and b is not None]
    return (max(hits) > BLUE_MARGIN) if hits else None


async def main():
    import loop
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    arm = Arm.from_robot(robot, "arm")
    t0 = time.perf_counter()
    mark = lambda s: print(f"  {s:<30s} t={time.perf_counter() - t0:5.1f} s")
    try:
        if await loop.teleop_running(robot):
            raise SystemExit("REFUSING: teleop is running")
        ok, off = await loop.check_pose(arm)
        if not ok:
            raise SystemExit(f"ABORT: arm not at home ({off:.2f} deg)")
        motion, cam = MotionClient.from_robot(robot, "builtin"), Camera.from_robot(robot, "overview-cam")
        mode = sys.argv[1] if len(sys.argv) > 1 else "aim"
        j = await go_show(arm, motion); mark(f"at SHOW joints {[round(v, 1) for v in j]}")
        if mode == "aim":
            print("  >>> aim overview-cam at the jaw tips now (20 s) <<<")
            await asyncio.sleep(20)
        counts = await look(arm, cam, j, mode); mark(f"frames: blue {counts}")
        if mode == "aim":
            st = json.load(open(STATE)); st["baseline"] = counts; json.dump(st, open(STATE, "w"), indent=1)
            print(f"  baseline saved: {counts}")
        else:
            print(f"  tape seen: {tape_seen(counts)}")
        pp.checked_joint_path([list((await arm.get_joint_positions()).values), j, pp.HOME])
        await arm.move_through_joint_positions([JointPositions(values=q) for q in (j, pp.HOME)]); mark("home")
        await Gripper.from_robot(robot, "gripper").do_command({"set": pp.INSPECT_POS})
    except BaseException as e:
        print(f"STOPPING ARM ({type(e).__name__}: {e})")
        try:
            await arm.stop()
        except Exception:
            pass
        raise
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
