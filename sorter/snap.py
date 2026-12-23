#!/usr/bin/env python3
"""Take one labelled photo from `cam` (home pose) for the crop-model dataset. Read-only.

    .venv/bin/python snap.py good "small screw standing"
    .venv/bin/python snap.py bad  "small screw blue tape"
Saves snaps/<good|bad>/<UTC time>_<label>.jpg and prints how many items the survey sees in it.
"""
import asyncio
import os
import sys
from datetime import datetime, timezone

import loop
import segment
from viam.components.camera import Camera

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    cls = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else ""
    assert cls in ("good", "bad"), "first argument must be good or bad"
    loop.load_env(os.path.join(HERE, ".env"))
    robot = await loop.connect()
    try:
        cam = Camera.from_robot(robot, "cam")
        imgs, _ = await cam.get_images()
        jpg = next(i for i in imgs if "jpeg" in str(i.mime_type)).data
        out = os.path.join(HERE, "snaps", sys.argv[3] if len(sys.argv) > 3 else cls)
        os.makedirs(out, exist_ok=True)
        t = datetime.now(timezone.utc).strftime("%H%M%S")
        safe = "".join(c if c.isalnum() else "-" for c in label)[:40]
        path = os.path.join(out, f"{t}_{safe}.jpg")
        open(path, "wb").write(jpg)
        from PIL import Image
        import io
        n = len(segment.survey(Image.open(io.BytesIO(jpg)).convert("RGB")))
        total = sum(len(os.listdir(os.path.join(HERE, "snaps", c))) for c in ("good", "bad") if os.path.isdir(os.path.join(HERE, "snaps", c)))
        print(f"saved {cls}: {os.path.relpath(path, HERE)}  ({n} blob(s) in view; {total} snaps so far)")
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
