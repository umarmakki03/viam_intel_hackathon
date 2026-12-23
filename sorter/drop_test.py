#!/usr/bin/env python3
"""Slow test of a drop route with nothing held. MOVES THE ARM; someone at the E-stop.

    .venv/bin/python drop_test.py box        # or reject
home -> base turned at home height -> drop pose -> open, pause 3 s -> back -> home -> gripper pos 1.
Speed is lowered to 20 deg/s for the test (arm DoCommand, not a config change) and restored to 60.
"""
import asyncio
import os
import sys
import time

from viam.components.arm import Arm
from viam.components.gripper import Gripper
from viam.proto.component.arm import JointPositions

import fk_check
import loop
import pickplace as pp

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    where = sys.argv[1]
    target = pp.DROP[where]
    if target is None:
        raise SystemExit(f"no '{where}' pose saved")
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    arm = Arm.from_robot(robot, "arm")
    t0 = time.perf_counter()
    mark = lambda s: print(f"  {s:<30s} t={time.perf_counter() - t0:5.1f} s")
    try:
        if await loop.teleop_running(robot):
            raise SystemExit("REFUSING: teleop is running")
        gripper = Gripper.from_robot(robot, "gripper")
        at_home, off = await loop.check_pose(arm)
        if not at_home:
            raise SystemExit(f"ABORT: arm not at home-pose ({off:.2f} deg)")
        via = list(pp.HOME); via[0] = target[0]
        pp.checked_joint_path([pp.HOME, via, target])
        pp.checked_joint_path([target, via, pp.HOME])
        G, zmin, _ = fk_check.check(target)
        print(f"drop-{where}: gripper will be at ({G[0,3]:.0f}, {G[1,3]:.0f}, {G[2,3]:.0f}), lowest gripper point z {zmin:.0f}")
        await arm.do_command({"set_speed": 20.0}); mark("speed 20 deg/s")
        await arm.move_to_joint_positions(JointPositions(values=via)); mark("base turned (home height)")
        await arm.move_to_joint_positions(JointPositions(values=target)); mark(f"at drop-{where}")
        await gripper.do_command({"set": pp.OPEN}); mark("gripper open; pausing 3 s")
        await asyncio.sleep(3)
        await arm.move_to_joint_positions(JointPositions(values=via)); mark("raised")
        await arm.move_to_joint_positions(JointPositions(values=pp.HOME)); mark("home")
        await gripper.do_command({"set": pp.INSPECT_POS}); mark("gripper pos 1")
    except BaseException as e:
        print(f"STOPPING ARM ({type(e).__name__}: {e})")
        try:
            await arm.stop()
        except Exception:
            pass
        raise
    finally:
        try:
            await arm.do_command({"set_speed": 60.0}); print("  speed restored to 60 deg/s")
        except Exception as e:
            print(f"  WARNING: could not restore speed ({e})")
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
