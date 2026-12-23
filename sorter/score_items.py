#!/usr/bin/env python3
"""Score every item in the current home-pose frame with the crop model + colour check. Read-only.

    .venv/bin/python score_items.py --label "hex nut" --expected good      # appends rows to EVAL.md
"""
import argparse
import asyncio
import io
import os
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from viam.components.camera import Camera
from viam.media.utils.pil import pil_to_viam_image
from viam.media.video import CameraMimeType
from viam.services.vision import VisionClient

import colour_check as cc
import crop
import loop
import segment

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scored")      # crops and a scores table land here


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    ap.add_argument("--expected", default="", help="good / defective / held-out")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    loop.load_env(os.path.join(HERE, ".env"))
    os.makedirs(OUT, exist_ok=True)
    robot = await loop.connect()
    try:
        cam, vis = Camera.from_robot(robot, "cam"), VisionClient.from_robot(robot, "anomaly-crop")
        imgs, _ = await cam.get_images()
        img = Image.open(io.BytesIO(next(i for i in imgs if "jpeg" in str(i.mime_type)).data)).convert("RGB")
        arr = np.asarray(img, dtype=np.float32)
        W, H = img.size
        its = [it for it in segment.survey(img) if cc.check(img, it["bbox"], arr)["item"]
               and not (it["bbox"][0] <= 8 or it["bbox"][1] <= 8 or it["bbox"][2] >= W - 8 or it["bbox"][3] >= H - 8)]
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        rows = []
        for k, it in enumerate(its):
            others = [o for o in its if o is not it]
            c, mp = crop.item_crop(img, it, others, arr)
            if c is None:
                continue
            t = time.perf_counter()
            cl = (await vis.get_classifications(pil_to_viam_image(c, CameraMimeType.JPEG), 1))[0]
            ms = (time.perf_counter() - t) * 1000
            score = cl.confidence if cl.class_name == "anomalous" else 1 - cl.confidence
            col = cc.check(img, it["bbox"], arr)
            c.save(f"{OUT}/{stamp.replace(':', '')}_{k}.jpg")
            print(f"item {k}: bbox {it['bbox']} {mp['length_mm']:.0f} mm {'standing' if mp['standing'] else 'lying'} | "
                  f"crop score {score:.3f} ({ms:.0f} ms) | colour {col['flag'] or 'clean'} "
                  f"(blue {col['blue_frac']:.3f}, rust {col['rust_frac']:.3f})")
            rows.append(f"| {stamp} | {a.label or '?'} (#{k}) | {a.expected or '?'} | {score:.3f} | "
                        f"{col['flag'] or 'clean'} b{col['blue_frac']:.3f} r{col['rust_frac']:.3f} |")
        if not its:
            print("no items in view")
        if rows and not a.no_eval:
            table = os.path.join(OUT, "scores.md")
            with open(table, "a") as f:
                if "## Crop model scores" not in open(table).read():
                    f.write("\n## Crop model scores (armfarm12-crop-patchcore v1, live, one item at a time)\n"
                            "| time (UTC) | item | expected | crop score | colour check |\n|---|---|---|---|---|\n")
                f.write("\n".join(rows) + "\n")
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
