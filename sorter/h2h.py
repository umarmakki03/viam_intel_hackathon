#!/usr/bin/env python3
"""Head-to-head, scoring only (NO motion): final_A vs final_B on the single part in view.

    .venv/bin/python h2h.py "zinc socket screw standing" good
    .venv/bin/python h2h.py "taped screw tape down" bad
Appends a row to h2h_results.csv and prints the running tally of correct decisions per version.
"""
import asyncio
import csv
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
OUT = os.path.join(HERE, "h2h_results.csv")


async def main():
    label, truth = sys.argv[1], sys.argv[2]
    assert truth in ("good", "bad")
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    try:
        cam = Camera.from_robot(robot, "cam")
        intr = await pp.intrinsics(cam)
        img, depth = await pp.frame(cam)
        items, _ = await pp.survey(robot, img, depth, intr)
        if len(items) != 1:
            print(f"expected exactly 1 part in view, found {len(items)}: place one part, hands out")
            return
        it = items[0]
        c, _ = crop.item_crop(img, it, [], np.asarray(img, dtype=np.float32))
        scores = {}
        for prof, svc in (("final_A", "anomaly-crop"), ("final_B", "anomaly-crop-test")):
            cl = (await VisionClient.from_robot(robot, svc).get_classifications(pil_to_viam_image(c, CameraMimeType.JPEG), 1))[0]
            scores[prof] = cl.confidence if cl.class_name == "anomalous" else 1 - cl.confidence
        flag, standing = it["colour"]["flag"], it["mp"]["standing"]
        dec = {p: loop.decide(scores[p], flag, standing, profile=p) for p in scores}
        want = "box" if truth == "good" else "reject"
        ok = {p: dec[p] == want for p in dec}
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["part", "truth", "pose", "colour", "A_score", "A_decision", "A_correct", "B_score", "B_decision", "B_correct"])
            w.writerow([label, truth, "standing" if standing else "lying", flag or "clean",
                        f"{scores['final_A']:.3f}", dec["final_A"], ok["final_A"], f"{scores['final_B']:.3f}", dec["final_B"], ok["final_B"]])
        print(f"{label} ({truth}, {'standing' if standing else 'lying'}, colour {flag or 'clean'}):")
        for p in ("final_A", "final_B"):
            print(f"  {p}: score {scores[p]:.3f} -> {'GOOD' if dec[p] == 'box' else 'BAD'}  {'✓' if ok[p] else '✗'}")
        rows = list(csv.DictReader(open(OUT)))
        a = sum(r["A_correct"] == "True" for r in rows); b = sum(r["B_correct"] == "True" for r in rows)
        print(f"tally after {len(rows)} part(s): final_A {a}/{len(rows)}   final_B {b}/{len(rows)}")
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
