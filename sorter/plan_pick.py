#!/usr/bin/env python3
"""Plan (print only) a scripted pick of one item from the current home-pose frame. Moves NOTHING.

    .venv/bin/python plan_pick.py            # plans for the largest lying, unflagged item
    .venv/bin/python plan_pick.py --save f.jpg
"""
import argparse
import asyncio
import io
import math
import os
import struct

import numpy as np
from PIL import Image, ImageDraw
from viam.components.camera import Camera
from viam.services.motion import MotionClient

import colour_check as cc
import grasp
import loop
import segment

HERE = os.path.dirname(os.path.abspath(__file__))


def decode_depth(raw):
    w, h = struct.unpack(">QQ", raw[8:24])
    return w, h, struct.unpack(f">{w * h}H", raw[24:24 + 2 * w * h])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    try:
        cam = Camera.from_robot(robot, "cam")
        props = await cam.get_properties()
        ip = props.intrinsic_parameters
        intr = {"fx": ip.focal_x_px, "fy": ip.focal_y_px, "cx": ip.center_x_px, "cy": ip.center_y_px}
        imgs, _ = await cam.get_images()
        color = next(i for i in imgs if "jpeg" in str(i.mime_type))
        depth = decode_depth(next(i for i in imgs if "dep" in str(i.mime_type)).data)
        img = Image.open(io.BytesIO(color.data)).convert("RGB")
        arr = np.asarray(img, dtype=np.float32)

        motion = MotionClient.from_robot(robot, "builtin")
        gpose = (await motion.get_pose("gripper", "world")).pose
        at_home, off = await loop.check_pose(loop.Arm.from_robot(robot, "arm"))
        print(f"arm at home-pose: {at_home} (max joint error {off:.2f} deg)")
        print(f"gripper now: x {gpose.x:.1f} y {gpose.y:.1f} z {gpose.z:.1f}  o=({gpose.o_x:.3f},{gpose.o_y:.3f},{gpose.o_z:.3f}) theta {gpose.theta:.1f}")

        # jaw closing direction in world = image +x direction at the image centre
        table_depth = grasp.depth_at(depth, intr["cx"], intr["cy"], r=8) or 411.0
        jaw_dir = await grasp.image_dir_in_world(robot, intr, intr["cx"], intr["cy"], 0.0, table_depth)
        print(f"table depth at image centre {table_depth:.0f} mm; jaws close along world angle {jaw_dir:.1f} deg")

        cands = []
        for k, it in enumerate(segment.survey(img)):
            col = cc.check(img, it["bbox"], arr)
            if not col["item"]:
                continue
            mp = grasp.mask_pose(img, it["bbox"], arr)
            if mp is None:
                continue
            zc = grasp.depth_at(depth, mp["cx"], mp["cy"]) or table_depth
            wx, wy, wz = await grasp.pixel_to_world(robot, intr, mp["cx"], mp["cy"], zc)
            _, _, wz_table = await grasp.pixel_to_world(robot, intr, mp["cx"], mp["cy"], table_depth)
            psi = await grasp.image_dir_in_world(robot, intr, mp["cx"], mp["cy"], mp["angle_img"], table_depth)
            cands.append(dict(k=k, bbox=it["bbox"], colour=col["flag"], **mp, wx=wx, wy=wy, wz_top=wz, psi=psi))
            print(f"item {k}: px ({mp['cx']:.0f},{mp['cy']:.0f}) img angle {mp['angle_img']:.0f} deg, "
                  f"{mp['length_mm']:.0f} x {mp['width_mm']:.0f} mm, {'STANDING' if mp['standing'] else 'lying'}, "
                  f"colour {col['flag'] or 'clean'}; world centre ({wx:.1f}, {wy:.1f}), top z {wz:.1f} "
                  f"(depth {zc:.0f} mm), axis {psi:.0f} deg")
        if a.save:
            d = ImageDraw.Draw(img)
            for c in cands:
                L = c["length_mm"] / grasp.MM_PER_PX_AT_TABLE / 2
                dx, dy = math.cos(math.radians(c["angle_img"])) * L, math.sin(math.radians(c["angle_img"])) * L
                d.line([(c["cx"] - dx, c["cy"] - dy), (c["cx"] + dx, c["cy"] + dy)], fill=(255, 0, 0), width=2)
                d.text((c["bbox"][0], c["bbox"][3] + 2), f"#{c['k']}", fill=(255, 0, 0))
            img.save(a.save)
        lying = [c for c in cands if not c["standing"] and not c["colour"]]
        if not lying:
            print("no lying, unflagged item to plan for")
            return
        c = max(lying, key=lambda c: c["length_mm"])
        delta = grasp.wrap90((c["psi"] + 90.0) - jaw_dir)      # world yaw (CCW) to put jaws across the axis
        theta = gpose.theta - delta                            # tool axis points down: CCW in world = -theta
        gz_grasp = grasp.GRASP_TIP_Z + grasp.CLAW_BELOW_GRIPPER
        gz_app = gz_grasp + grasp.APPROACH_ABOVE
        print(f"\nPLAN for item {c['k']} ({c['length_mm']:.0f} mm, lying, axis {c['psi']:.0f} deg): yaw change {delta:+.1f} deg")
        steps = [
            ("gripper open", "gripper DoCommand {'set': 400}  (40 mm opening)"),
            ("approach", f"motion.move gripper -> world ({c['wx']:.1f}, {c['wy']:.1f}, {gz_app:.1f}), o=(0,0,-1), theta {theta:.1f}"),
            ("check", "take a cam frame: the item should be centred under the jaws and run vertically in the image"),
            ("descend", f"motion.move gripper -> z {gz_grasp:.1f} (model jaw tips {grasp.GRASP_TIP_Z:.0f} mm above table), linear constraint"),
            ("close", "gripper.grab()"),
            ("lift", f"motion.move gripper -> z {gz_app:.1f}, linear constraint"),
            ("(drop)", "drop pose not saved yet: put it back down (reverse: descend, open, lift)"),
            ("home", "home-pose SetPosition(2)"),
        ]
        for i, (n, s) in enumerate(steps, 1):
            print(f"  {i}. {n:13s} {s}")
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
