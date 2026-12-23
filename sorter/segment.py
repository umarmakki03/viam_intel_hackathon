"""Colour segmentation of items against the white table in a 640x480 home-pose frame."""
from collections import deque

from PIL import Image, ImageChops, ImageFilter, ImageOps

SEG_SCALE = 4                 # segment on a 160x120 copy
SEG_DIFF = 28                 # grey-level difference from the local background that counts as "object"
SEG_SAT = 60                  # or colour saturation above this (catches blue marks)
SEG_MIN_CELLS = 4             # min blob size in 160x120 cells (~64 px at full res)
JAW_MASK = (380, 430, 560, 480)   # gripper jaw tips (closed) at the bottom edge: never an item
EDGE = 12                     # ignore a thin border


def survey(img):
    """Return blobs as dicts with bbox (full-res px), centroid and cell count, from one RGB frame."""
    W, H = img.size
    w, h = W // SEG_SCALE, H // SEG_SCALE
    g = ImageOps.grayscale(img)
    diff = ImageChops.difference(g, g.filter(ImageFilter.BoxBlur(25))).resize((w, h), Image.BOX)
    sat = img.convert("HSV").split()[1].resize((w, h), Image.BOX)
    d, s = diff.load(), sat.load()

    def masked(x, y):
        X, Y = x * SEG_SCALE, y * SEG_SCALE
        if X < EDGE or Y < EDGE or X >= W - EDGE or Y >= H - EDGE:
            return True
        x0, y0, x1, y1 = JAW_MASK
        return x0 <= X <= x1 and y0 <= Y <= y1

    on = [[(d[x, y] > SEG_DIFF or s[x, y] > SEG_SAT) and not masked(x, y) for x in range(w)] for y in range(h)]
    seen = [[False] * w for _ in range(h)]
    items = []
    for y in range(h):
        for x in range(w):
            if not on[y][x] or seen[y][x]:
                continue
            q, cells = deque([(x, y)]), []
            seen[y][x] = True
            while q:
                cx, cy = q.popleft()
                cells.append((cx, cy))
                for dx in (-2, -1, 0, 1, 2):
                    for dy in (-2, -1, 0, 1, 2):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and on[ny][nx] and not seen[ny][nx]:
                            seen[ny][nx] = True
                            q.append((nx, ny))
            if len(cells) < SEG_MIN_CELLS:
                continue
            xs, ys = [c[0] for c in cells], [c[1] for c in cells]
            bbox = (min(xs) * SEG_SCALE, min(ys) * SEG_SCALE, (max(xs) + 1) * SEG_SCALE, (max(ys) + 1) * SEG_SCALE)
            items.append({"bbox": bbox, "centroid": (sum(xs) / len(xs) * SEG_SCALE, sum(ys) / len(ys) * SEG_SCALE),
                          "cells": len(cells)})
    return sorted(items, key=lambda it: (it["centroid"][1], it["centroid"][0]))
