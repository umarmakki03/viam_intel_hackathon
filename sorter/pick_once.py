#!/usr/bin/env python3
"""One continuous scripted pick, then put it back (or drop it) and return home. MOVES THE ARM.
Run only with someone at the E-stop. Uses the same survey/pick/drop code as loop.py (pickplace.py).

    .venv/bin/python pick_once.py                 # largest item (lying or standing), put back in place
    .venv/bin/python pick_once.py --standing      # only consider standing items
    .venv/bin/python pick_once.py --drop box      # drop into the good box instead of putting back
"""
import argparse
import asyncio
import os
import time

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gripper import Gripper
from viam.components.switch import Switch
from viam.proto.common import Pose, PoseInFrame
from viam.services.motion import MotionClient

import loop
import pickplace as pp

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standing", action="store_true")
    ap.add_argument("--lying", action="store_true")
    ap.add_argument("--drop", choices=["box", "reject"], default=None)
    a = ap.parse_args()
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    arm = Arm.from_robot(robot, "arm")
    t0 = last = time.perf_counter()

    def mark(name):
        nonlocal last
        now = time.perf_counter()
        print(f"  {name:<20s} {1000 * (now - last):7.0f} ms  (t={now - t0:5.2f} s)")
        last = now

    try:
        if await loop.teleop_running(robot):
            raise SystemExit("REFUSING: teleop is running")
        gripper, cam = Gripper.from_robot(robot, "gripper"), Camera.from_robot(robot, "cam")
        motion, home = MotionClient.from_robot(robot, "builtin"), Switch.from_robot(robot, "home-pose")
        at_home, off = await loop.check_pose(arm)
        if not at_home:
            raise SystemExit(f"ABORT: arm not at home-pose ({off:.2f} deg)")
        if not await pp.wait_still(cam):
            raise SystemExit("ABORT: scene never became still")
        mark("still check")
        intr = await pp.intrinsics(cam)
        img, depth = await pp.frame(cam)
        items, table_depth = await pp.survey(robot, img, depth, intr)
        if a.standing:
            items = [i for i in items if i["mp"]["standing"]]
        if a.lying:
            items = [i for i in items if not i["mp"]["standing"]]
        if not items:
            raise SystemExit("ABORT: no suitable item in view")
        it = max(items, key=lambda i: i["mp"]["mask_px"])
        home_theta = (await motion.get_pose("gripper", "world")).pose.theta
        theta = pp.gripper_theta(home_theta, it, await pp.jaw_dir(robot, intr, table_depth))
        m = it["mp"]
        print(f"target: {m['length_mm']:.0f} x {m['width_mm']:.0f} mm {'STANDING' if m['standing'] else 'lying'}, "
              f"top z {it['top_z']:.1f}, at ({it['wx']:.1f}, {it['wy']:.1f}); grasp z {it['grasp_z']:.1f}, theta {theta:.1f}")
        mark("survey + plan")
        if not await pp.pick(motion, gripper, it, theta, mark):
            await home.set_position(2); await gripper.do_command({"set": pp.INSPECT_POS})
            raise SystemExit("FAIL: not holding after grab/lift (went home)")
        print(f"  holding after lift: yes (pos {(await gripper.do_command({'get': True})).get('pos')})")
        if a.drop:
            await pp.drop(arm, gripper, a.drop, mark)
        else:
            pose = lambda z: PoseInFrame(reference_frame="world", pose=Pose(x=it["wx"], y=it["wy"], z=z, o_x=0, o_y=0, o_z=-1, theta=theta))
            await motion.move("gripper", pose(it["grasp_z"] + 1.0), constraints=(pp.LINEAR_THIN if it["mp"].get("thin") else pp.LINEAR)); mark("lower to place")
            await gripper.do_command({"set": pp.OPEN});                                     mark("release")
            await motion.move("gripper", pose(it["grasp_z"] + 100.0), constraints=(pp.LINEAR_THIN if it["mp"].get("thin") else pp.LINEAR)); mark("lift empty")
            await home.set_position(2);                                                      mark("home")
            await gripper.do_command({"set": pp.INSPECT_POS});                               mark("gripper to pos 1")
        print(f"DONE in {time.perf_counter() - t0:.1f} s")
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
