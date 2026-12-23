"""Item crops for the crop anomaly model. Used for training data AND at run time, so both match.

Crop = fixed 192x192 px (~13 cm at home-pose height) square centred on the item's mask centre,
rotated so the item's long axis is vertical, neighbouring items painted over with the local table
colour, then resized to 256x256 (the model's input size). Fixed scale: no per-item zoom.
"""
import numpy as np
from PIL import Image

import colour_check as cc
import grasp

CROP = 192
OUT = 256


def item_crop(img, item, others=(), arr=None):
    a = np.asarray(img, dtype=np.float32) if arr is None else arr
    H, W = a.shape[:2]
    mp = grasp.mask_pose(img, item["bbox"], a)
    if mp is None:
        return None, None
    b = item["bbox"]
    box = (max(0, b[0] - cc.PAD), max(0, b[1] - cc.PAD), min(W, b[2] + cc.PAD), min(H, b[3] + cc.PAD))
    table = tuple(int(v) for v in cc._ring_colour(a, box, W, H))
    work = img.copy()
    for o in others:                                   # hide neighbours
        ob = o["bbox"]
        work.paste(table, (max(0, ob[0] - 6), max(0, ob[1] - 6), min(W, ob[2] + 6), min(H, ob[3] + 6)))
    # pad with the table colour first, so crops near the image edge never contain black
    P = CROP
    big = Image.new("RGB", (W + 2 * P, H + 2 * P), table)
    big.paste(work, (P, P))
    cx, cy = mp["cx"] + P, mp["cy"] + P
    rot = big.rotate(mp["angle_img"] - 90.0, resample=Image.BILINEAR, center=(cx, cy), fillcolor=table)
    h = CROP // 2
    c = rot.crop((int(cx) - h, int(cy) - h, int(cx) + h, int(cy) + h))
    return c.resize((OUT, OUT), Image.BILINEAR), mp
