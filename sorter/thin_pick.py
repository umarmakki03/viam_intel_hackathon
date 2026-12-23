#!/usr/bin/env python3
"""Thin flat part (washer) pick with stepwise lowering. MOVES THE ARM; someone at the E-stop.

Tries the grab at gripper z 71, 70, 69 (jaw tips ~+1, 0, -1 mm vs the table with the measured 70 mm
offset). Hard floor z 69: lower would press the jaws into the table (collision sensitivity is 0).
On success: lift, home, pause 5 s, carry it back to the same spot, release, home.
"""
import asyncio
import os
import time

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gripper import Gripper
from viam.components.switch import Switch
from viam.proto.common import Pose, PoseInFrame
from viam.services.motion import MotionClient

import grasp
import loop
import pickplace as pp

HERE = os.path.dirname(os.path.abspath(__file__))
TRY_Z = [71.0, 70.0, 69.0]
FLOOR_Z = 69.0


async def main():
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    arm = Arm.from_robot(robot, "arm")
    t0 = time.perf_counter()
    mark = lambda s: print(f"  {s:<28s} t={time.perf_counter() - t0:5.2f} s")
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
        intr = await pp.intrinsics(cam)
        img, depth = await pp.frame(cam)
        items, td = await pp.survey(robot, img, depth, intr)
        thin = [i for i in items if i["mp"].get("thin")]
        if not thin:
            raise SystemExit(f"ABORT: no thin flat part found ({len(items)} other item(s))")
        it = thin[0]
        theta = pp.gripper_theta((await motion.get_pose("gripper", "world")).pose.theta, it, await pp.jaw_dir(robot, intr, td))
        print(f"target: washer {it['mp']['length_mm']:.0f} mm, top z {it['top_z']:.1f}, at ({it['wx']:.1f}, {it['wy']:.1f}), theta {theta:.1f}")
        pose = lambda z: PoseInFrame(reference_frame="world", pose=Pose(x=it["wx"], y=it["wy"], z=z, o_x=0, o_y=0, o_z=-1, theta=theta))
        up = TRY_Z[0] + grasp.APPROACH_ABOVE
        await gripper.do_command({"set": pp.OPEN}); mark("open")
        await motion.move("gripper", pose(up)); mark("approach")
        held, used = False, None
        for z in TRY_Z:
            assert z >= FLOOR_Z
            await motion.move("gripper", pose(z), constraints=pp.LINEAR_THIN); mark(f"descend to z {z:.0f}")
            await gripper.grab()
            held = (await gripper.is_holding_something()).is_holding_something
            pos = (await gripper.do_command({"get": True})).get("pos")
            mark(f"grab at z {z:.0f}: holding={held} (pos {pos})")
            if held:
                used = z
                break
            await gripper.do_command({"set": pp.OPEN}); mark("open, try 1 mm lower")
        if not held:
            await motion.move("gripper", pose(up), constraints=pp.LINEAR_THIN); mark("lift (empty)")
            await home.set_position(2); await gripper.do_command({"set": pp.INSPECT_POS}); mark("home")
            raise SystemExit(f"FAIL: not picked down to the floor z {FLOOR_Z:.0f}; likely an x/y offset, not height")
        await motion.move("gripper", pose(up), constraints=pp.LINEAR_THIN); mark("lift")
        await home.set_position(2); mark("home (holding)")
        held = (await gripper.is_holding_something()).is_holding_something
        print(f"  holding at home: {held}")
        if not held:
            await gripper.do_command({"set": pp.INSPECT_POS})
            raise SystemExit("FAIL: picked but dropped during lift/home (edge grip too weak); stopped at home")
        print("  pausing 5 s")
        await asyncio.sleep(5); mark("pause done")
        await motion.move("gripper", pose(up)); mark("back over the spot")
        await motion.move("gripper", pose(used + 1.0), constraints=pp.LINEAR_THIN); mark("lower to place")
        await gripper.do_command({"set": pp.OPEN}); mark("release")
        await motion.move("gripper", pose(up), constraints=pp.LINEAR_THIN); mark("lift empty")
        await home.set_position(2); await gripper.do_command({"set": pp.INSPECT_POS}); mark("home")
        print(f"DONE: picked at gripper z {used:.0f} (jaw tips ~{used - grasp.CLAW_BELOW_GRIPPER:+.0f} mm vs table)")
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
