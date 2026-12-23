#!/usr/bin/env python3
"""Forward kinematics of the xArm6 (from the arm's own kinematics file) + collision check of the
gripper, claws and claw-tips boxes against the table / walls / ceiling, along joint-space paths.
Joint moves (arm.move_to_joint_positions) do NOT go through the motion planner, so this is the check."""
import json, os, sys
import numpy as np

KIN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xarm6_kinematics.json")))
T = {l["id"]: [l["translation"][k] for k in "XYZ"] for l in KIN["links"]}
AX = {j["id"]: [j["axis"][k] for k in "XYZ"] for j in KIN["joints"]}
CHAIN = [("waist", None), ("base_top", "t"), ("shoulder", None), ("upper_arm", "t"), ("elbow", None),
         ("upper_forearm", "t"), ("forearm_rot", None), ("lower_forearm", "t"), ("wrist", None),
         ("wrist_link", "t"), ("gripper_rot", None), ("gripper_mount", "t")]
JOINTS = ["waist", "shoulder", "elbow", "forearm_rot", "wrist", "gripper_rot"]

def rot(axis, deg):
    a = np.array(axis, float); a /= np.linalg.norm(a); t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    M = np.eye(4); M[:3, :3] = R; return M

def trans(v):
    M = np.eye(4); M[:3, 3] = v; return M

def fk(q):
    M = np.eye(4); qi = dict(zip(JOINTS, q))
    for name, kind in CHAIN:
        M = M @ (trans(T[name]) if kind == "t" else rot(AX[name], qi[name]))
    M = M @ rot([1, 0, 0], 180)                                # end frame: z out of the flange (verified at home)
    G = M @ trans([0, 0, 105]) @ rot([0, 0, 1], 180)          # gripper frame (fragment: z 105, th 180)
    return M, G

# boxes in the gripper frame: (centre, dims) -- from GetGeometries + claw-tips
BOXES = {"case-gripper": ([0, 0, -50], [50, 100, 100]), "claws": ([0, 0, -2.5], [40, 170, 105]),
         "claw-tips": ([0, 0, 61], [40, 170, 22])}

def corners(G, c, d):
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                p = np.array([c[0] + sx * d[0] / 2, c[1] + sy * d[1] / 2, c[2] + sz * d[2] / 2, 1.0])
                out.append((G @ p)[:3])
    return np.array(out)

def check(q):
    _, G = fk(q)
    allc = np.vstack([corners(G, *BOXES[b]) for b in BOXES])
    zmin, xmax, ymin, zmax = allc[:, 2].min(), allc[:, 0].max(), allc[:, 1].min(), allc[:, 2].max()
    issues = []
    if zmin < 0: issues.append(f"table: lowest gripper point z {zmin:.0f}")
    if xmax > 690: issues.append(f"wall-front: x {xmax:.0f} > 690")
    if ymin < -450: issues.append(f"wall-side: y {ymin:.0f} < -450")
    if zmax > 1000: issues.append(f"ceiling: z {zmax:.0f}")
    return G, zmin, issues

def path(points, steps=40):
    out = []
    for a, b in zip(points, points[1:]):
        for k in range(steps + 1):
            out.append([x + (y - x) * k / steps for x, y in zip(a, b)])
    return out

if __name__ == "__main__":
    HOME = [2.569, -36.495, -40.789, -0.542, 77.678, 0.278]
    G = fk(HOME)[1]
    print(f"FK check at home: gripper ({G[0,3]:.1f}, {G[1,3]:.1f}, {G[2,3]:.1f})  [robot reports (299.5, 11.7, 325.1)]")
    BOXP = {"drop-box (good)": [56.11, 40.68, -107.02, -4.21, 39.23, 10.87],
            "drop-reject (bad)": [75.0, 6.78, -57.44, -18.88, 17.93, 27.56]}
    for name, box in BOXP.items():
        via = list(HOME); via[0] = box[0]
        G, zmin, iss = check(box)
        print(f"\n{name}: gripper at ({G[0,3]:.0f}, {G[1,3]:.0f}, {G[2,3]:.0f}), pointing {np.round(G[:3,2],2)}, lowest point z {zmin:.0f}  {'; '.join(iss) or 'clear'}")
        worst = None
        for leg, pts in (("home -> via", [HOME, via]), ("via -> box", [via, box]), ("box -> via", [box, via]), ("via -> home", [via, HOME])):
            bad = [(q, check(q)) for q in path(pts)]
            hits = [(q, r) for q, r in bad if r[2]]
            lo = min(r[1] for _, r in bad)
            print(f"  {leg:12s} lowest point z {lo:5.0f}  " + (f"COLLIDES at {len(hits)} samples, e.g. {hits[0][1][2]}" if hits else "clear"))
