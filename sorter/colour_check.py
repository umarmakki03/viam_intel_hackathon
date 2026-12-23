"""Per-item colour check (v2): flags blue tape/marks and rust on an item's mask.

v2 changes (Nov 14, after today's light showed a diagonal shadow band and warm reflections):
- Each item is normalised against the table in a ring right around it (not the whole frame),
  so a shadow band or a bright patch elsewhere doesn't shift its colours.
- Decisions use FRACTIONS of the item's mask (blue or rust pixels / mask pixels), so a small
  screw with a small blue mark can still trigger.
- Very bright (specular) pixels are ignored for the rust rule: reflections caused false rust hits.
- Items with too few mask pixels are not items (edge/vignette/shadow blobs).
- Hand check: a hand is a LARGE skin-coloured area; small warm patches on the table don't count.
"""
import numpy as np
from PIL import Image

# PIL HSV scale: H 0-255 for 0-360 deg, S and V 0-255
BLUE_H = (130, 185)          # ~183-260 deg; under today's light tape reads cyan (H 140-145), like zinc
BLUE_S = 160                 # tape is strongly saturated
BLUE_MINUS_RED = 60          # tape has almost no red; zinc's blue tint keeps more red
RUST_H = (5, 30)             # ~7-42 deg (orange/brown)
RUST_S = 90
RUST_V_MAX = 200             # ignore specular/bright pixels for rust (normalised V)
V_MIN = 35                   # ignore near-black
OBJ_DIFF = 28                # grey-level difference from the ring's table colour that counts as item
RING = 14                    # ring width (px) around the padded bbox used as the local table colour
PAD = 4
MIN_MASK = 120               # fewer item pixels than this: not an item
FRAC = {"blue": 0.03, "rust": 0.12}   # blue tuned on both days (blue_grid.py); rust UNRELIABLE under Nov 14 light, see EVAL.md
FOREIGN_S = 110              # normalised saturation of a coloured (non-metal) object
FOREIGN_FRAC = 0.25          # share of the part's pixels that must be that colour
HAND_FRAC = 0.03             # skin-coloured share of the frame that counts as a hand (~9k px)


def _ring_colour(a, box, W, H):
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - RING), max(0, y0 - RING), min(W, x1 + RING), min(H, y1 + RING)
    outer = a[Y0:Y1, X0:X1].reshape(-1, 3)
    keep = np.ones((Y1 - Y0, X1 - X0), bool)
    keep[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    ring = outer[keep.reshape(-1)]
    # robust table colour: median of the brighter half (drops shadows and neighbouring parts)
    g = ring.mean(axis=1)
    ring = ring[g >= np.median(g)]
    return np.median(ring, axis=0)


def check(img, bbox, arr=None):
    """Return {'blue','rust','mask','blue_frac','rust_frac','flag','item'} for one item bbox."""
    a = np.asarray(img, dtype=np.float32) if arr is None else arr
    H, W = a.shape[:2]
    box = (max(0, bbox[0] - PAD), max(0, bbox[1] - PAD), min(W, bbox[2] + PAD), min(H, bbox[3] + PAD))
    x0, y0, x1, y1 = box
    table = _ring_colour(a, box, W, H)
    patch = a[y0:y1, x0:x1]
    n = np.clip(patch / np.maximum(table, 1) * 200, 0, 255).astype(np.uint8)
    m = np.abs(patch.mean(axis=2) - table.mean()) > OBJ_DIFF
    hsv = np.asarray(Image.fromarray(n).convert("HSV"), dtype=np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bmr = n[..., 2].astype(np.int16) - n[..., 0].astype(np.int16)
    blue = int((m & (v >= V_MIN) & (h >= BLUE_H[0]) & (h <= BLUE_H[1]) & (s >= BLUE_S) & (bmr >= BLUE_MINUS_RED)).sum())
    rust = int((m & (v >= V_MIN) & (v <= RUST_V_MAX) & (h >= RUST_H[0]) & (h <= RUST_H[1]) & (s >= RUST_S)).sum())
    # foreign colour: strong non-metal, non-blue, non-rust colour (green/yellow/red objects like the random cube)
    foreign = int((m & (v >= 50) & (s >= FOREIGN_S) & (((h >= 40) & (h <= 125)) | (h >= 215))).sum())
    mask = int(m.sum())
    out = {"blue": blue, "rust": rust, "mask": mask, "item": mask >= MIN_MASK,
           "blue_frac": blue / mask if mask else 0.0, "rust_frac": rust / mask if mask else 0.0,
           "foreign_frac": foreign / mask if mask else 0.0, "flag": None}
    if out["item"]:
        if out["blue_frac"] >= FRAC["blue"] and blue >= 8:
            out["flag"] = "blue"
        elif out["foreign_frac"] >= FOREIGN_FRAC:
            out["flag"] = "foreign"
        elif out["rust_frac"] >= FRAC["rust"]:
            out["flag"] = "rust"
    return out


def hand_fraction(img):
    """Share of the frame that is skin-coloured AND clearly darker/warmer than the white table."""
    a = np.asarray(img.resize((160, 120)), dtype=np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    table_v = np.median(a.max(axis=2))
    skin = (r > 95) & (g > 40) & (b > 20) & (r - b > 40) & (r - g > 15) & (a.max(axis=2) < table_v - 15)
    return float(skin.mean())


def hand_in_view(img):
    return hand_fraction(img) >= HAND_FRAC
