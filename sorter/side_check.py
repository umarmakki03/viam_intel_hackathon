#!/usr/bin/env python3
"""Show the held part to overview-cam from several wrist angles and look for blue tape (underside).
MOVES THE ARM. Also usable stand-alone as a test (nothing held):

    .venv/bin/python side_check.py            # home -> SIDE -> rotate -45/+45 -> home, saves overview-cam frames
"""
import asyncio
import io
import os
import sys
import time

import numpy as np
from PIL import Image
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.proto.component.arm import JointPositions

import fk_check
import pickplace as pp

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE = [-9.21, -45.63, -30.10, -42.23, 58.35, -0.55]      # teammate's recorded pose in front of overview-cam (FK-checked)
ROT = [0, -45, 45]                                         # wrist (joint 6) offsets for the frames
OUT = os.path.join(HERE, "snaps", "side")


def side_poses():
    out = []
    for off in ROT:
        p = list(SIDE); p[5] = SIDE[5] + off; out.append(p)
    return out


def blue_pixels(img, roi=None):
    """Strong blue (tape-like) pixels: hue ~190-260 deg, saturated, little red."""
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    if roi:
        x0, y0, x1, y1 = roi
        a = a[y0:y1, x0:x1]
    hsv = np.asarray(Image.fromarray(a.astype(np.uint8)).convert("HSV"), dtype=np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return int(((h >= 130) & (h <= 185) & (s >= 140) & (v >= 40) & (a[..., 2] - a[..., 0] >= 60)).sum())


async def look(arm, overview, tag, mark=print, return_home=True):
    """From wherever the arm is (holding or not): go to SIDE, grab a frame at each wrist angle, come back
    to home. Returns (frames, blue pixel counts). Every joint path is FK-checked first."""
    now = list((await arm.get_joint_positions()).values)
    poses = side_poses()
    pp.checked_joint_path([now, pp.HOME, SIDE] + poses + [pp.HOME])
    await arm.move_through_joint_positions([JointPositions(values=q) for q in (pp.HOME, SIDE)]); mark("to SIDE")
    frames, blues = [], []
    os.makedirs(OUT, exist_ok=True)
    for k, q in enumerate(poses):
        if k:
            await arm.move_to_joint_positions(JointPositions(values=q))
        try:
            img = None
            for _ in range(6):
                try:
                    imgs, _ = await overview.get_images()
                    img = Image.open(io.BytesIO(imgs[0].data)).convert("RGB"); break
                except Exception:
                    await asyncio.sleep(0.15)
            if img is None:
                raise RuntimeError("no frame")
            frames.append(img)
            blues.append(blue_pixels(img))
            img.save(os.path.join(OUT, f"{time.strftime('%H%M%S')}_{tag}_rot{ROT[k]:+d}.jpg"))
        except Exception as e:
            print(f"    overview-cam frame failed ({type(e).__name__})")
            blues.append(None)
    mark(f"looked ({len(frames)} frames)")
    if return_home:
        await arm.move_to_joint_positions(JointPositions(values=pp.HOME)); mark("back home")
    return frames, blues


async def main():
    import loop
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    arm = Arm.from_robot(robot, "arm")
    t0 = time.perf_counter()
    mark = lambda s: print(f"  {s:<24s} t={time.perf_counter() - t0:5.1f} s")
    try:
        if await loop.teleop_running(robot):
            raise SystemExit("REFUSING: teleop is running")
        ok, off = await loop.check_pose(arm)
        if not ok:
            raise SystemExit(f"ABORT: arm not at home ({off:.2f} deg)")
        tag = sys.argv[1] if len(sys.argv) > 1 else "empty"
        if tag == "aim":
            # hold at SIDE for 20 s so overview-cam can be aimed at the jaws, then do the normal look
            pp.checked_joint_path([list((await arm.get_joint_positions()).values), pp.HOME, SIDE])
            await arm.move_through_joint_positions([JointPositions(values=q) for q in (pp.HOME, SIDE)]); mark("at SIDE")
            print("  >>> aim overview-cam at the jaw tips now (20 s) <<<")
            await asyncio.sleep(20)
        frames, blues = await look(arm, Camera.from_robot(robot, "overview-cam"), tag, mark)
        print(f"blue pixels per frame (wrist 0/-45/+45): {blues}")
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
