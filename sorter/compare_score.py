#!/usr/bin/env python3
"""Score every part in the current home frame with two crop-model services side by side. Read-only.

    .venv/bin/python compare_score.py anomaly-crop anomaly-crop-test
"""
import asyncio
import os
import sys

import numpy as np
from viam.components.camera import Camera
from viam.media.utils.pil import pil_to_viam_image
from viam.media.video import CameraMimeType
from viam.services.vision import VisionClient

import crop
import loop
import pickplace as pp

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    names = sys.argv[1:] or ["anomaly-crop", "anomaly-crop-test"]
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    try:
        cam = Camera.from_robot(robot, "cam")
        intr = await pp.intrinsics(cam)
        img, depth = await pp.frame(cam)
        items, _ = await pp.survey(robot, img, depth, intr)
        vis = {n: VisionClient.from_robot(robot, n) for n in names}
        print(f"{'slot':4s} {'part':22s} " + " ".join(f"{n:>18s}" for n in names) + "  colour")
        for it in sorted(items, key=lambda i: loop.slot_of(i["mp"]["cx"], i["mp"]["cy"])):
            c, _ = crop.item_crop(img, it, [o for o in items if o is not it], np.asarray(img, dtype=np.float32))
            scores = []
            for n in names:
                cl = (await vis[n].get_classifications(pil_to_viam_image(c, CameraMimeType.JPEG), 1))[0]
                scores.append(cl.confidence if cl.class_name == "anomalous" else 1 - cl.confidence)
            m = it["mp"]
            print(f"{loop.slot_of(m['cx'], m['cy']):4d} {m['length_mm']:3.0f} mm {'standing' if m['standing'] else 'lying':8s}      "
                  + " ".join(f"{s:18.3f}" for s in scores) + f"  {it['colour']['flag'] or 'clean'}")
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
