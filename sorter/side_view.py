"""overview-cam side view: table-plane homography (world x,y -> overview pixel) + per-part colour check.

overview-cam looks across the table at an angle, so it sees the SIDES of parts (tape on a standing screw's
shaft, the flank of a lying part) that the top-down wrist camera can't. Calibrated once from parts matched
between the two cameras (calib below); valid while overview-cam isn't moved.
"""
import io
import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "side_view_calib.json")
PX_PER_MM_UP = 1.15            # image pixels per mm of height near the middle of the table (from standing screws)


def fit_homography(world_xy, pix):
    A = []
    for (X, Y), (u, v) in zip(world_xy, pix):
        A.append([X, Y, 1, 0, 0, 0, -u * X, -u * Y, -u])
        A.append([0, 0, 0, X, Y, 1, -v * X, -v * Y, -v])
    _, _, Vt = np.linalg.svd(np.array(A, dtype=float))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def project(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def load():
    if not os.path.exists(CALIB):
        return None
    return np.array(json.load(open(CALIB))["H"])


def roi(H, wx, wy, height_mm, width_mm, W=640, Hh=480):
    """Box around the part in the overview image: from its base up by its height."""
    u, v = project(H, wx, wy)
    half = max(10, 0.6 * width_mm * PX_PER_MM_UP) + 6
    top = height_mm * PX_PER_MM_UP + 10
    x0, x1 = int(max(0, u - half)), int(min(W, u + half))
    y0, y1 = int(max(0, v - top)), int(min(Hh, v + 8))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def colour_in_roi(img, box):
    """(blue pixels, share of saturated non-blue pixels) inside box."""
    a = np.asarray(img.crop(box).convert("RGB"), dtype=np.int16)
    hsv = np.asarray(img.crop(box).convert("HSV"), dtype=np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = (h >= 130) & (h <= 185) & (s >= 110) & (v >= 40) & (a[..., 2] - a[..., 0] >= 45)
    other = (s >= 110) & (v >= 60) & ~blue & ~((h >= 20) & (h <= 45))      # exclude the yellow tape border hue
    return int(blue.sum()), float(other.mean())


async def grab(cam, tries=8):
    """overview-cam drops frames (USB); retry a few times."""
    import asyncio
    for _ in range(tries):
        try:
            imgs, _ = await cam.get_images()
            return Image.open(io.BytesIO(imgs[0].data)).convert("RGB")
        except Exception:
            await asyncio.sleep(0.2)
    return None
