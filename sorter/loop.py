#!/usr/bin/env python3
"""Track 3 run loop for armfarm12: survey -> score -> decide -> log -> pick -> drop -> repeat.

SAFETY
  - Default is a DRY RUN: nothing moves. Only --live moves the arm and gripper.
  - Refuses to start if teleop is running.
  - arm.stop() on any error or Ctrl-C.
  - Every cycle waits until the scene is still (no hands, nobody moving items), then re-surveys.
  - Targets must be fully in view and on the table (hands/held objects rejected by height).
  - Descents/lifts go through the motion planner (table, walls, ceiling, claw-tips);
    drop moves are joint moves and are checked with fk_check before they run.

ONE POSE FOR EVERYTHING: survey and inspection both use the home-pose frame (cam ~412 mm), the
height the models were trained at. Gripper at the inspection opening (pos 1) for every frame.

DECISION per item
  binary (Nov 14, 13:55): crop score (armfarm12-crop-patchcore v2 via `anomaly-crop`) < T_CUT -> box, else reject;
  colour check (blue tape/marks) flag -> reject (blue marks are defects by definition)
  The log line is written BEFORE the first motion for that item.

    .venv/bin/python loop.py                  # dry run: survey, score, decide, log to sort_log.dryrun.csv, print the moves
    .venv/bin/python loop.py --live           # the real run (someone at the E-stop), logs to sort_log.csv
"""
import argparse
import asyncio
import io
import os
import time
from datetime import datetime, timezone

from PIL import Image
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gripper import Gripper
from viam.components.switch import Switch
from viam.media.utils.pil import pil_to_viam_image
from viam.media.video import CameraMimeType
from viam.robot.client import RobotClient
from viam.services.generic import Generic
from viam.services.motion import MotionClient
from viam.services.vision import VisionClient
from grpclib.exceptions import GRPCError, StreamTerminatedError

import crop
import pickplace as pp
from sort_log import SortLog

ADDRESS = "armfarm12-main.310sld03v2.viam.cloud"
PROFILE = os.environ.get("SORT_PROFILE", "final_B")      # final_A or final_B (see decide())
CROP_VISION = {"final_A": "anomaly-crop", "final_B": "anomaly-crop-test"}[PROFILE]   # v2 / v3
T_CUT = 0.90            # 14:00: clean parts scored 0.43-0.89 live; only strong anomalies by score, blue marks via colour
T_LOW = 0.50            # crop model v2 (13:40): long good screw 0.43 -> box; small screws (good or taped) 0.57-0.63 -> hold
T_HIGH = 0.70           # v2: blue-band screw 0.84 -> reject; no good item above 0.63 in the test set
MAX_CYCLES = 400               # hard stop; enough for 6-8 items with retries and mid-run additions
MAX_RECONNECTS = 3
IDLE_END_S = float(os.environ.get("IDLE_END_S", "600"))   # 15:23: keep watching until Ctrl-C (10 min cap)
ATTEMPTS = 3            # per round: each retry looks again and goes 1 mm lower
MAX_FAILS = 6           # two rounds; then the item is left (logged) so the arm can't loop forever
ROLL_MM = 60            # a retried item is followed if it rolled up to this far
SAME_ITEM_MM = 40       # an item within this distance of a logged one is the same item
HOME_JOINTS_DEG = pp.HOME
HOME_TOL_DEG = 0.5


def is_connection_error(e):
    """Dropped link / expired session (the machine stops the arm itself). NOT planner or hardware errors."""
    if isinstance(e, (StreamTerminatedError, ConnectionError, asyncio.TimeoutError)):
        return True
    if isinstance(e, GRPCError):
        msg = f"{e.status} {e.message}".upper()
        return any(k in msg for k in ("SESSION_EXPIRED", "UNAVAILABLE", "CONNECTION", "DEADLINE_EXCEEDED"))
    return False


def load_env(path):
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


async def connect():
    opts = RobotClient.Options.with_api_key(api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"])
    return await RobotClient.at_address(ADDRESS, opts)


async def check_pose(arm):
    j = (await arm.get_joint_positions()).values
    off = max(abs(a - b) for a, b in zip(j, HOME_JOINTS_DEG))
    return off <= HOME_TOL_DEG, off


class Clock:
    def __init__(self):
        self.t0 = self.last = time.perf_counter()

    def mark(self, name):
        now = time.perf_counter()
        print(f"    {name:<20s} {1000 * (now - self.last):7.0f} ms  (t={now - self.t0:6.2f} s)")
        self.last = now


STANDING_SAFETY_NET = False  # 15:00: user: no hold. Standing parts decided by v3 score like the rest


def decide(score, colour_flag, standing=False, profile=None):
    """final_A (2:16 PM rehearsal logic): v2 model; reject if score >= T_CUT or blue/rust; same for standing and lying.
    final_B (3:10 PM): v3 model; lying by score (T_CUT), standing by colour only; blue/rust/foreign -> reject."""
    profile = profile or PROFILE
    if profile == "final_A":
        if colour_flag in ("blue", "rust"):
            return "reject"
        return "box" if score < T_CUT else "reject"
    if colour_flag:
        return "reject"                 # blue tape/mark, foreign colour (random object), or rust
    if standing:
        return "box"                    # crop scores are unreliable for standing parts; clean colour -> good
    return "box" if score < T_CUT else "reject"


def slot_of(u, v, W=640, H=480):
    """Position number in the home view: top row 1-2-3 (left to right), bottom row 4-5-6."""
    col = min(2, int(u // (W / 3)))
    row = 0 if v < H / 2 else 1
    return row * 3 + col + 1


def save_run_summary(logged, here, tag):
    import csv
    d = os.path.join(here, "runs"); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{tag}_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slot", "item", "decision", "score", "colour", "length_mm", "pose", "outcome"])
        for l in sorted(logged, key=lambda l: (l.get("slot", 9), l["n"])):
            w.writerow([l.get("slot"), l["n"], {"box": "good", "reject": "bad"}.get(l["decision"], l["decision"]), f"{l.get('score', 0):.3f}",
                        l.get("flag") or "clean", f"{l.get('length', 0):.0f}", "standing" if l.get("standing") else "lying",
                        l.get("outcome", "")])
    print(f"run summary saved: {os.path.relpath(path, here)}")
    for l in sorted(logged, key=lambda l: (l.get("slot", 9), l["n"])):
        print(f"  slot {l.get('slot')}: item {l['n']:2d} { {'box': 'GOOD', 'reject': 'BAD'}.get(l['decision'], l['decision'].upper()):4s} "
              f"score {l.get('score', 0):.3f} {l.get('flag') or 'clean':5s} {l.get('length', 0):3.0f} mm "
              f"{'standing' if l.get('standing') else 'lying':8s} -> {l.get('outcome', '')}")


def save_run_frame(img, items, logged, here):
    """runs/<time>.jpg: every part numbered with score/decision, for checking decisions after a run."""
    from PIL import ImageDraw
    d = os.path.join(here, "runs"); os.makedirs(d, exist_ok=True)
    im = img.copy(); dr = ImageDraw.Draw(im)
    for it in items:
        l = find(logged, it["wx"], it["wy"])
        n = l["n"] if l else "?"
        col = (220, 0, 0) if it.get("decision") == "reject" else (0, 150, 0)
        dr.rectangle(it["bbox"], outline=col, width=2)
        dr.text((it["bbox"][0], max(0, it["bbox"][1] - 12)), f"#{n} {it.get('score', 0):.2f} {it.get('decision', '')}"
                + (f" {it['colour']['flag']}" if it["colour"]["flag"] else ""), fill=col)
    im.save(os.path.join(d, time.strftime("%H%M%S") + ".jpg"), quality=90)


async def teleop_running(robot):
    try:
        st = await Generic.from_robot(robot, "teleop").do_command({"command": "status"})
        return bool(((st.get("pairs") or {}).get("main", st)).get("running"))
    except Exception as e:
        print(f"(could not read teleop status: {type(e).__name__}); treating as running")
        return True


async def score_items(vis, img, items):
    for it in items:
        others = [o for o in items if o is not it]
        c, _ = crop.item_crop(img, it, others)
        cl = (await vis.get_classifications(pil_to_viam_image(c, CameraMimeType.JPEG), 1))[0]
        it["score"] = cl.confidence if cl.class_name == "anomalous" else 1 - cl.confidence
        it["decision"] = decide(it["score"], it["colour"]["flag"], it["mp"]["standing"])
        if it["mp"].get("nopick") == "too big to grip":
            it["decision"] = "reject"     # 16:49: a part too big for the gripper is not a fastener -> foreign -> bad


def find(items, x, y, radius=None):
    r = radius or SAME_ITEM_MM
    near = [i for i in items if abs(i["wx"] - x) < r and abs(i["wy"] - y) < r]
    return min(near, key=lambda i: (i["wx"] - x) ** 2 + (i["wy"] - y) ** 2) if near else None


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="move the arm and gripper")
    ap.add_argument("--log", default=None)
    ap.add_argument("--show-rotation", action="store_true",
                    help="after each pick, show the part to overview-cam at the SIDE pose (wrist 0/-45/+45) and save frames")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    load_env(os.path.join(here, ".env"))
    log_path = a.log or os.path.join(here, "sort_log.csv" if a.live else "sort_log.dryrun.csv")
    print(f"mode: {'LIVE' if a.live else 'DRY RUN (no motion)'}  log: {log_path}  profile {PROFILE} ({CROP_VISION}), cut T_CUT={T_CUT} (box below, reject at/above; colour flag -> reject)")

    state = {"logged": [], "current": None}        # survives reconnects: what is logged, what is in the gripper
    with SortLog(log_path) as log:
        for attempt in range(1, MAX_RECONNECTS + 2):
            robot = await connect()
            arm = Arm.from_robot(robot, "arm")
            try:
                if attempt == 1 and await teleop_running(robot):
                    raise SystemExit("REFUSING TO START: teleop is running. Stop it first.")
                if attempt > 1 and a.live:
                    gripper = Gripper.from_robot(robot, "gripper")
                    print(f"RECONNECTED (attempt {attempt}); recovering to home")
                    await pp.recover_home(arm, gripper)
                    cur = state["current"]
                    if cur and not cur["done"] and (await gripper.is_holding_something()).is_holding_something:
                        print(f"    still holding item {cur['n']}: finishing its drop at '{cur['decision']}'")
                        await pp.drop(arm, gripper, cur["decision"])
                        cur["done"] = True
                    await gripper.do_command({"set": pp.INSPECT_POS})
                await run(robot, arm, a, log, state, here)
                return
            except Exception as e:
                if not is_connection_error(e):
                    raise
                print(f"CONNECTION LOST ({type(e).__name__}: {str(e)[:80]}); the machine stops the arm on its own. Reconnecting...")
                try:
                    await robot.close()
                except Exception:
                    pass
                await asyncio.sleep(2)
                continue
            except BaseException as e:
                print(f"STOPPING ARM ({type(e).__name__}: {e})")
                try:
                    await arm.stop()
                except Exception:
                    pass
                if state["logged"]:
                    save_run_summary(state["logged"], here, time.strftime("%H%M%S"))
                raise
            finally:
                try:
                    await robot.close()
                except Exception:
                    pass
        raise SystemExit(f"gave up after {MAX_RECONNECTS} reconnects")


async def run(robot, arm, a, log, state, here):
    gripper, cam = Gripper.from_robot(robot, "gripper"), Camera.from_robot(robot, "cam")
    motion, vis = MotionClient.from_robot(robot, "builtin"), VisionClient.from_robot(robot, CROP_VISION)
    home = Switch.from_robot(robot, "home-pose")
    intr = await pp.intrinsics(cam)
    home_theta = (await motion.get_pose("gripper", "world")).pose.theta
    import grasp as _g
    _g.clear_cam_transform()
    live = await _g.pixel_to_world(robot, intr, 200, 150, 400.0)
    await _g.cache_cam_transform(robot)
    cached = await _g.pixel_to_world(robot, intr, 200, 150, 400.0)
    err = max(abs(a - b) for a, b in zip(live, cached))
    print(f"cam->world cached (check vs live: {err:.2f} mm)")
    if err > 1.0:
        _g.clear_cam_transform()
        print("  cache disagrees with live transform; using live calls")
    logged = state["logged"]        # {"n","wx","wy","decision","done"}; survives reconnects
    for cycle in range(1, MAX_CYCLES + 1):
        print(f"cycle {cycle}")
        ck = Clock()
        at_home, off = await check_pose(arm)
        if not at_home:
            raise RuntimeError(f"arm not at home-pose (max joint error {off:.2f} deg)")
        gpos = (await gripper.do_command({"get": True})).get("pos")
        if gpos is None or abs(gpos - pp.INSPECT_POS) > 15:
            if not a.live:
                raise RuntimeError(f"gripper at {gpos}, not the inspection opening (dry run won't move it)")
            await gripper.do_command({"set": pp.INSPECT_POS})
        if not await pp.wait_still(cam):
            raise RuntimeError("scene never became still")
        ck.mark("still check")
        img, depth = await pp.frame(cam)
        t_frame = datetime.now(timezone.utc)
        items, table_depth = await pp.survey(robot, img, depth, intr)
        ck.mark("survey")
        todo = [i for i in items if not (find_logged := next((l for l in logged if abs(l["wx"] - i["wx"]) < SAME_ITEM_MM
                                                              and abs(l["wy"] - i["wy"]) < SAME_ITEM_MM), None))
                or not find_logged["done"]]
        if not todo:
            idle = time.monotonic() - state.setdefault("idle_since", time.monotonic())
            if idle >= IDLE_END_S:
                print(f"no new parts for {IDLE_END_S:.0f} s; done")
                save_run_summary(logged, here, time.strftime("%H%M%S"))
                break
            if idle < 0.5:
                print(f"    table clear; watching for new parts (Ctrl-C to stop; summary is saved on stop)")
            await asyncio.sleep(1.5)
            continue
        state.pop("idle_since", None)
        fresh = [i for i in todo if not find(logged, i["wx"], i["wy"]) and "score" not in i]
        await score_items(vis, img, fresh)
        for i in todo:
            if i not in fresh:
                l = find(logged, i["wx"], i["wy"])
                i["decision"], i["score"] = l["decision"], l.get("score", 0.0)
        ck.mark("score")
        # Re-identify moved items: an unfinished logged item that is no longer seen + a new item of similar
        # size and colour flag = the same item moved (judge move / bump). Update its position; never re-log it.
        unseen = [l for l in logged if not l["done"] and not find(items, l["wx"], l["wy"])]
        for it in todo:
            if find(logged, it["wx"], it["wy"]) or not unseen:
                continue
            L = it["mp"]["length_mm"]
            match = [l for l in unseen if "length" in l and abs(l["length"] - L) <= 0.25 * max(L, 1)
                     and bool(l.get("flag")) == bool(it["colour"]["flag"])]
            if not match and len(unseen) == 1:
                match = unseen[:]          # only one part vanished: it's this one, even if it fell over / rolled far
            if len(match) == 1:
                m = match[0]
                print(f"    item {m['n']} moved: ({m['wx']:.0f},{m['wy']:.0f}) -> ({it['wx']:.0f},{it['wy']:.0f}); same log line")
                m["wx"], m["wy"] = it["wx"], it["wy"]
                it["decision"], it["score"] = m["decision"], m.get("score", 0.0)
                unseen.remove(m)
        for it in todo:                 # log every newly seen item before any motion
            if not find(logged_items := [dict(wx=l["wx"], wy=l["wy"]) for l in logged], it["wx"], it["wy"]):
                n = len(logged) + 1
                it["_new"] = True
                row = log.record(n, it["decision"], it["score"], seen_at=t_frame)
                logged.append(dict(n=n, wx=it["wx"], wy=it["wy"], decision=it["decision"], score=it["score"], done=False,
                                   length=it["mp"]["length_mm"], flag=it["colour"]["flag"],
                                   slot=slot_of(it["mp"]["cx"], it["mp"]["cy"]), standing=it["mp"]["standing"],
                                   outcome="pending"))
                print(f"    item {n}: {it['mp']['length_mm']:.0f} mm {'standing' if it['mp']['standing'] else 'lying'} "
                      f"at ({it['wx']:.0f},{it['wy']:.0f}) crop {it['score']:.3f} colour {it['colour']['flag'] or 'clean'} "
                      f"-> {it['decision']}  logged {row['timestamp']}")
        new_now = [it for it in todo if it.get("_new")]
        if new_now:
            save_run_frame(img, todo, logged, here)
        ck.mark("decide+log")
        def fails_of(i):
            l = next((l for l in logged if abs(l["wx"] - i["wx"]) < SAME_ITEM_MM and abs(l["wy"] - i["wy"]) < SAME_ITEM_MM), None)
            return l.get("fails", 0) if l else 0
        todo.sort(key=fails_of)
        it = todo[0]
        entry = next(l for l in logged if abs(l["wx"] - it["wx"]) < SAME_ITEM_MM and abs(l["wy"] - it["wy"]) < SAME_ITEM_MM)
        where = entry["decision"]
        if it["mp"].get("nopick") == "too close to another object":
            # wait for the neighbour to go: pick the others first; if only blocked parts remain, count as idle
            pickable = [i for i in todo if not i["mp"].get("nopick")]
            if pickable:
                todo.remove(it); todo.insert(len(todo), it)
                it = pickable[0]
                entry = next(l for l in logged if abs(l["wx"] - it["wx"]) < SAME_ITEM_MM and abs(l["wy"] - it["wy"]) < SAME_ITEM_MM)
                where = entry["decision"]
            else:
                entry["outcome"] = "left: too close to another object"
                idle = time.monotonic() - state.setdefault("idle_since", time.monotonic())
                if idle >= IDLE_END_S:
                    print(f"only blocked parts left for {IDLE_END_S:.0f} s; done")
                    save_run_summary(logged, here, time.strftime("%H%M%S"))
                    break
                await asyncio.sleep(1.5)
                continue
        if it["mp"].get("nopick"):
            print(f"    item {entry['n']}: {it['mp']['nopick']}, decision '{where}' logged; pick skipped, left in place")
            entry["done"] = True; entry["outcome"] = f"left: {it['mp']['nopick']}"
            continue
        if it["mp"].get("thin"):
            # Thin flat part (washer): the decision was logged from its score like any other item,
            # but the gripper can't hold a 1-2 mm edge reliably, so don't pick it. Marked done, so
            # later re-surveys match it by position and neither retry nor re-log it.
            print(f"    item {entry['n']}: thin flat part, decision '{where}' logged; pick skipped, left in place")
            entry["done"] = True; entry["outcome"] = "left: thin flat part"
            continue
        theta = pp.gripper_theta(home_theta, it, await pp.jaw_dir(robot, intr, table_depth))
        if pp.DROP.get(where) is None:
            print(f"    item {entry['n']}: no '{where}' drop pose saved; leaving it in place")
            entry["done"] = True; entry["outcome"] = f"left: {where} (no {where} pose)"
            continue
        if not a.live:
            entry["outcome"] = f"dry run: would go to {'GOOD box' if where == 'box' else 'BAD box'}"
            print(f"    [dry run] would pick item {entry['n']} at ({it['wx']:.1f},{it['wy']:.1f}) grasp z {it['grasp_z']:.1f} "
                  f"theta {theta:.1f}, then drop at '{where}' via the turned-base home pose")
            pp.checked_joint_path([pp.HOME, [pp.DROP[where][0]] + pp.HOME[1:], pp.DROP[where]])
            entry["done"] = True
            continue
        state["current"] = entry
        ok = False
        target = it
        for attempt in range(ATTEMPTS):
            lower = float(attempt)                      # 0, 1, 2 mm below the planned grasp height
            if attempt:
                print(f"    item {entry['n']}: attempt {attempt + 1}/{ATTEMPTS}, looking again (it may have rolled), {lower:.0f} mm lower")
                await home.set_position(2); await gripper.do_command({"set": pp.INSPECT_POS})
                await pp.wait_still(cam)
                img, depth = await pp.frame(cam)
                seen_now = (await pp.survey(robot, img, depth, intr))[0]
                again = find(seen_now, target["wx"], target["wy"], radius=ROLL_MM)
                if again is None:
                    others = [l for l in logged if l is not entry and not l["done"]]
                    unmatched = [i for i in seen_now if not find(others, i["wx"], i["wy"]) and not find([l for l in logged if l["done"]], i["wx"], i["wy"])]
                    if len(unmatched) == 1:
                        again = unmatched[0]
                        print(f"    item {entry['n']}: rolled to ({again['wx']:.0f},{again['wy']:.0f}); following it")
                if again is None:
                    print(f"    item {entry['n']}: not found near its last position; it will be re-surveyed next cycle")
                    break
                if again["mp"].get("nopick"):
                    print(f"    item {entry['n']}: now {again['mp']['nopick']}; leaving it for the next cycle")
                    break
                entry["wx"], entry["wy"] = again["wx"], again["wy"]     # follow it if it rolled
                target = again
            th = pp.gripper_theta(home_theta, target, await pp.jaw_dir(robot, intr, table_depth))
            ok = await pp.pick(motion, gripper, target, th, ck.mark, lower_mm=lower)
            if ok:
                break
        if not ok:
            entry["fails"] = entry.get("fails", 0) + ATTEMPTS
            await home.set_position(2); await gripper.do_command({"set": pp.INSPECT_POS})
            if entry["fails"] >= MAX_FAILS:
                print(f"    item {entry['n']}: NOT PICKED after {entry['fails']} attempts; leaving it (decision '{where}' stays logged)")
                entry["outcome"] = f"left: not picked after {entry['fails']} attempts"
                with open(os.path.join(here, "sort_notes.txt"), "a") as f:
                    f.write(f"{datetime.now(timezone.utc).isoformat()} item {entry['n']} not picked after {entry['fails']} attempts\n")
                entry["done"] = True
            else:
                print(f"    item {entry['n']}: not picked yet; back of the queue, another round after the others")
            continue
        if a.show_rotation:
            try:
                import side_check
                ov = Camera.from_robot(robot, "overview-cam")
                frames, blues = await side_check.look(arm, ov, f"item{entry['n']}", ck.mark)
                entry["side_frames"] = len(frames)
                print(f"    item {entry['n']}: shown to overview-cam at wrist 0/-45/+45: {len(frames)} frame(s) saved in snaps/side")
            except Exception as e:
                if is_connection_error(e):
                    raise
                print(f"    item {entry['n']}: side view skipped ({type(e).__name__}: {str(e)[:60]})")
        await pp.drop(arm, gripper, where, ck.mark)
        entry["done"] = True
        entry["outcome"] = f"picked -> {'GOOD box' if where == 'box' else 'BAD box'}"
    else:
        print(f"stopped after MAX_CYCLES={MAX_CYCLES}")


if __name__ == "__main__":
    asyncio.run(main())
