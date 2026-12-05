# -*- coding: utf-8 -*-
"""
Self-test without a camera: synthetic photos check calibration, pose, planner, per-photo checks and extra views.
Run: python tests/test_core.py [--out output_folder]
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import calibrate_r50  # noqa: E402
from lf_analysis import (OPTION_NAMES, CaptureSession, RailFrame, average_rotation, camera_center, measure_photo,  # noqa: E402
                         plan_capture, rail_position_1d, rot_angle_deg, tenengrad, translation_fixed_R)
from lf_analysis import roi_box  # noqa: E402
from lf_common import (CALIB_DIR, DATA_DIR, DEFAULT_SETTINGS, FolderWatcher, Intrinsics,  # noqa: E402
                       board_object_points, imwrite_unicode)
from synth_scene import SynthScene  # noqa: E402

PASS, FAIL = [], []


def data_folder(prefix):
    # the real-run folders carry a description after the prefix (e.g. "real time A (...)"), so match by prefix
    import glob
    hits = sorted(glob.glob(os.path.join(DATA_DIR, prefix + "*")))
    return hits[0] if hits else os.path.join(DATA_DIR, prefix)


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")


def make_intr(scene):
    # synthetic photos are saved as JPEG, so the intrinsics source is jpg; a source / format mismatch is rejected
    return Intrinsics(scene.K, scene.dist, scene.size, "jpg", True, "", "synthetic ground truth")


# ------------------------------------------------------------------ planner: the three examples of guide section 6
def test_planner():
    print("\n[1] Planner: the examples of guide section 6 (f=1200 px, B=40 mm, budget 17)")
    cfg = dict(DEFAULT_SETTINGS, budget=17)

    def plan(z_near, z_far):
        return plan_capture(1200 * 40 / z_far, 1200 * 40 / z_near, 40.0, 1.25, 32, cfg)

    p = plan(550, 600)
    check("shallow scene 550-600 mm -> 9 views every 4 turns", p.option == "full_res" and p.step_turns == 4 and p.n_views == 9,
          f"{p.option} every {p.step_turns} turns, {p.n_views} views")
    p = plan(450, 600)
    check("medium scene 450-600 mm -> long side 750, 17 views every 2 turns",
          p.option == "reduce_res" and p.proc_long == 750 and p.step_turns == 2 and p.n_views == 17,
          f"{p.option} long side {p.proc_long}, every {p.step_turns} turns, {p.n_views} views")
    p = plan(400, 900)
    check("deep scene 400-900 mm -> 17 views within budget + synthesis", p.option == "budget_synth" and p.n_views == 17 and p.synth_per_gap >= 1,
          f"{p.option} {p.n_views} views, {p.synth_per_gap} to synthesize per pair")
    p = plan(590, 600)
    check("almost flat -> at least min_views views", p.n_views >= cfg["min_views"], f"{p.n_views} views")
    # budget larger than the travel and even 1 turn above delta_max: cover the whole travel, never beyond the rail
    p = plan_capture(1200 * 40 / 900, 1200 * 40 / 400, 40.0, 1.25, 32, dict(cfg, budget=40))
    check("budget 40, deep scene -> every turn over 0-32, not beyond the rail",
          p.step_turns == 1 and max(p.positions) == 32 and min(p.positions) == 0 and p.n_views == 33,
          f"{p.option} every {p.step_turns} turns, {p.n_views} views, turns {min(p.positions)}-{max(p.positions)}")


# ------------------------------------------------------------------ calibration
def test_calibration(out):
    print("\n[2] Calibration: 24 synthetic distorted chessboard photos, is the ground truth recovered?")
    folder = os.path.join(out, "calib_images")
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(3)
    gt_dist = np.array([-0.09, 0.05, 0.0004, -0.0003, 0.0])
    W, H, f = 1800, 1200, 1500.0
    K = np.array([[f, 0, 905.0], [0, f * 1.001, 590.0], [0, 0, 1]])
    sc = SynthScene(size=(W, H), f=f, depths=(), dist=gt_dist, ss=2)
    sc.K = K
    plane = next(p for p in sc.planes if p["ppm"] == 6.0)
    sc.planes = [plane]
    for i in range(24):
        # the board at random places and tilts (camera around the board), so every 3x3 cell gets corners
        Z = rng.uniform(520, 800)
        rx, ry, rz = rng.uniform(-35, 35), rng.uniform(-35, 35), rng.uniform(-15, 15)
        Rb = cv2.Rodrigues(np.radians([rx, ry, rz]))[0]
        c_uv = np.array([rng.uniform(0.2, 0.8) * W, rng.uniform(0.25, 0.75) * H])
        target = np.array([(c_uv[0] - K[0, 2]) / K[0, 0] * Z, (c_uv[1] - K[1, 2]) / K[1, 1] * Z, Z])
        a, b = Rb[:, 0], Rb[:, 1]
        center_board = np.array([4 * 25.0, 2.5 * 25.0])
        O = target - center_board[0] * a - center_board[1] * b
        sc.b_O, sc.b_a, sc.b_b = O, a, b
        ppm = plane["ppm"]
        off = (ppm * 25 + ppm * 25 - 0.5) / ppm
        plane["O"], plane["a"], plane["b"] = O - off * a - off * b, a, b
        sc.save(os.path.join(folder, f"CAL_{i:04d}.JPG"), sc.render(0, noise=1.0))

    args = SimpleNamespace(images=folder, source="jpg", cols=9, rows=6, square=25.0, model="k1k2p",
                           prune=2.5, out=os.path.join(out, "calib_out"), show=False)
    res = calibrate_r50.run(args)
    Kc, d = res["K"], res["dist"]
    check("fx error < 0.3%", abs(Kc[0, 0] / K[0, 0] - 1) < 0.003, f"{Kc[0, 0]:.1f} vs {K[0, 0]:.1f}")
    check("cx, cy error < 3 px", abs(Kc[0, 2] - K[0, 2]) < 3 and abs(Kc[1, 2] - K[1, 2]) < 3,
          f"({Kc[0, 2]:.1f}, {Kc[1, 2]:.1f}) vs ({K[0, 2]}, {K[1, 2]})")
    check("k1 error < 0.01", abs(d[0] - gt_dist[0]) < 0.01, f"{d[0]:.4f} vs {gt_dist[0]}")
    check("RMS < 0.5 px", res["rms"] < 0.5, f"{res['rms']:.3f} px")
    intr = Intrinsics.load(os.path.join(args.out, "r50_intrinsics_jpg.json"))
    check("intrinsics JSON reads back", abs(intr.K[0, 0] - Kc[0, 0]) < 1e-6 and intr.size == (W, H), intr.describe())


# ------------------------------------------------------------------ pose accuracy
def test_pose(out):
    print("\n[3] Pose: position accuracy of free PnP, fixed orientation and the 1-D rail solve")
    sc = SynthScene()
    cfg = dict(DEFAULT_SETTINGS)
    intr = make_intr(sc)
    folder = os.path.join(out, "pose")
    os.makedirs(folder, exist_ok=True)
    obj = board_object_points(*sc.board, sc.square)
    turns = list(range(0, 33, 4))
    ms = []
    for t in turns:
        p = os.path.join(folder, f"P_{t:02d}.JPG")
        sc.save(p, sc.render(t))
        ms.append(measure_photo(p, intr, cfg))
    check("chessboard found in all 9 photos", all(m.board_ok for m in ms), f"reprojection {np.mean([m.reproj_px for m in ms]):.3f} px")
    R_ref = average_rotation([ms[0].R, ms[-1].R])
    gt = np.array([t * sc.pitch for t in turns])

    def positions(centers):
        rail = RailFrame(R_ref, centers[0], centers[-1], 32)
        return np.array([rail.position(c)[0] for c in centers]), np.array([rail.position(c)[1] for c in centers])

    free = [camera_center(m.R, m.tvec) for m in ms]
    fixed = [camera_center(R_ref, translation_fixed_R(m.corners, obj, m.K, m.dist, R_ref)) for m in ms]
    pf, _ = positions(free)
    px, off = positions(fixed)
    rail = RailFrame(R_ref, fixed[0], fixed[-1], 32)
    p1 = np.array([rail_position_1d(m.corners, obj, m.K, m.dist, R_ref, rail) for m in ms])
    # compare only the shape of the relative motion: ends excluded, do the middle points deviate from even spacing
    e_free = np.abs(pf - pf[0] - gt * (pf[-1] - pf[0]) / gt[-1])
    e_fix = np.abs(px - gt * px[-1] / gt[-1])
    e_1d = np.abs(p1 - p1[0] - gt * (p1[-1] - p1[0]) / gt[-1])
    print(f"    free PnP:            max position error {e_free.max():.3f} mm")
    print(f"    fixed orientation:   max position error {e_fix.max():.3f} mm")
    print(f"    1-D rail solve:      max position error {e_1d.max():.3f} mm")
    rot = [rot_angle_deg(m.R, R_ref) for m in ms]
    print(f"    free PnP orientation jitter (truth 0): max {max(rot):.3f} deg")
    # criterion: position noise far below the rejection threshold pos_tol_mm, so good photos are not called "miscranked"
    check("1-D solve error < 1/5 of the rejection threshold", e_1d.max() < cfg["pos_tol_mm"] / 5, f"{e_1d.max():.3f} mm")
    check("1-D solve beats fixed orientation, which beats free PnP", e_1d.max() < e_fix.max() < e_free.max())
    # rendering aliasing makes PnP orientation noise larger than on real photos (about 0.02 deg real;
    # rot_trust_deg = 0.1 deg was set on real photos)
    check("orientation noise on synthetic photos < 0.3 deg", max(rot) < 0.3, f"{max(rot):.3f} deg")
    B = np.linalg.norm(fixed[-1] - fixed[0])
    check("measured baseline ~ 40 mm", abs(B - 40) < 0.2, f"{B:.3f} mm")
    check("off-rail noise below the warning threshold", off.max() < cfg["off_axis_warn_mm"] / 2, f"{off.max():.3f} mm")
    t_avg = np.mean([m.t_analysis for m in ms])
    print(f"    analysis time per photo {t_avg:.2f} s (2400x1600 JPEG)")


# ------------------------------------------------------------------ folder watching
def test_watcher(out):
    print("\n[4] Folder watching: files written in two parts count only when complete; CR3 and JPG are paired")
    folder = os.path.join(out, "watch")
    shutil.rmtree(folder, ignore_errors=True)      # files left from a previous run would be ignored as "existing"
    os.makedirs(os.path.join(folder, "2026_11_02"), exist_ok=True)
    old = os.path.join(folder, "OLD_0001.JPG")
    with open(old, "wb") as f:
        f.write(b"x" * 100)
    w = FolderWatcher(folder, stable_s=0.8, raw_wait_s=2.0)
    t = time.time()
    jpg = os.path.join(folder, "2026_11_02", "IMG_0002.JPG")
    with open(jpg, "wb") as f:
        f.write(b"x" * 100)
    check("a file that just appeared is not complete", w.poll(t)[0] == [])
    with open(jpg, "ab") as f:
        f.write(b"x" * 100)
    check("a file still growing is not complete", w.poll(t + 0.5)[0] == [])
    check("stable for less than 0.8 s is not complete", w.poll(t + 1.0)[0] == [])
    ready, _ = w.poll(t + 1.6)
    check("returned once stable (also in sub-folders)", len(ready) == 1 and ready[0]["jpg"] == jpg)
    check("existing old files are ignored", not any("OLD" in r["path"] for r in ready))
    check("not returned twice", w.poll(t + 2.0)[0] == [])
    raw = os.path.join(folder, "2026_11_02", "IMG_0002.CR3")
    with open(raw, "wb") as f:
        f.write(b"x" * 500)
    w.poll(t + 2.1)
    ready, late = w.poll(t + 3.0)
    check("a CR3 arriving after its JPEG is reported as late", ready == [] and len(late) == 1 and late[0][1] == raw)
    raw2 = os.path.join(folder, "IMG_0003.CR3")
    with open(raw2, "wb") as f:
        f.write(b"x" * 500)
    w.poll(t + 4.0)
    check("with only a CR3, wait for the JPEG first", w.poll(t + 5.0)[0] == [])
    ready, _ = w.poll(t + 6.5)
    check("without a JPEG, use the CR3", len(ready) == 1 and ready[0]["path"] == raw2)

    # CR3-only mode: no waiting for JPEG, JPEGs are treated as absent
    folder2 = os.path.join(out, "watch_raw")
    shutil.rmtree(folder2, ignore_errors=True)
    os.makedirs(folder2)
    w = FolderWatcher(folder2, stable_s=0.8, kind="raw")
    t = time.time()
    for name in ("IMG_0001.CR3", "IMG_0001.JPG"):
        with open(os.path.join(folder2, name), "wb") as f:
            f.write(b"x" * 300)
    w.poll(t)
    ready, _ = w.poll(t + 1.0)
    check("CR3 mode: returned as soon as complete, no JPEG wait", len(ready) == 1 and ready[0]["path"].endswith("IMG_0001.CR3"),
          f"{len(ready)} returned")
    check("CR3 mode: JPEG ignored", ready and not ready[0]["jpg"])
    with open(os.path.join(folder2, "IMG_0002.JPG"), "wb") as f:
        f.write(b"x" * 300)
    w.poll(t + 2.0)
    check("transfer notice while the JPEG is there first", w.waiting == ["img_0002"], str(w.waiting))
    with open(os.path.join(folder2, "IMG_0002.CR3"), "wb") as f:
        f.write(b"x" * 300)
    w.poll(t + 3.0)
    ready, _ = w.poll(t + 4.0)
    check("no notice once the CR3 is complete", len(ready) == 1 and w.waiting == [], str(w.waiting))


# ------------------------------------------------------------------ full closed loop
def run_session(sc, cfg, folder, faults=None, roi=None, verbose=True, press_review=False, skip_extra=False,
                events=None, fail_decide=None):
    """Simulated operator: read the session instruction -> crank the rail -> shoot -> analyse. faults: by photo number.
    press_review: after the first completion press "Check for extra views" once and take the suggested views.
    skip_extra: click "Skip extra views and finish" as soon as the extra views start.
    events: change "the scene" from a photo number on, and keep it (not faults, must not cause retakes):
        {"cam_rot": (rx, ry, rz)} the camera is turned by these degrees from this photo on (rail base / clamp twisted)
        {"board_yaw": deg, "board_shift": (x, y, z)} the background chessboard was bumped
    fail_decide: the adaptive analysis number that fails (as a crashed background job in the GUI)"""
    os.makedirs(folder, exist_ok=True)
    intr = make_intr(sc)
    S = CaptureSession(folder, cfg, intr)
    faults = faults or {}
    events = events or {}
    turns = 0.0          # turns really cranked
    cam_rot = (0.0, 0.0, 0.0)
    n = 0
    log = []
    n_decide = [0]

    def run_actions(actions):
        for a in actions:
            if a == "need_plan":
                run_actions(S.apply_planning(S.planning_job()()))
            elif a == "need_review":
                run_actions(S.apply_review(S.review_job()()))
            elif a == "need_decide":
                n_decide[0] += 1
                if n_decide[0] == fail_decide:
                    run_actions(S.fail_busy("simulated analysis failure"))
                else:
                    run_actions(S.apply_decision(S.decide_job()()))

    while n < 80:
        if S.state == "done":
            if not press_review:
                break
            press_review = False
            if S.request_review() is None:
                run_actions(S.apply_review(S.review_job(allow_extra=True)()))
            continue
        if skip_extra and S.state == "capture_extra":
            S.finish()
            continue
        ins = S.instr
        n += 1
        turns += ins["move_turns"]
        f = faults.get(n, {})
        ev = events.get(n, {})
        if "cam_rot" in ev:
            cam_rot = ev["cam_rot"]
        if "board_yaw" in ev or "board_shift" in ev:
            sc.move_board(ev.get("board_yaw", 0.0), ev.get("board_shift", (0.0, 0.0, 0.0)))
        extra = f.get("turns", 0)
        img = sc.render(turns + extra, rot_deg=cam_rot, motion_blur=f.get("blur", 0), gain=f.get("gain", 1.0),
                        occlude=f.get("occlude", False), projector=ins.get("projector") == "on")
        turns += extra
        p = os.path.join(folder, f"IMG_{n:04d}.JPG")
        sc.save(p, img)
        acts = S.handle(measure_photo(p, intr, cfg))
        shot = S.shots[-1]
        log.append({"n": n, "fault": f, "event": ev, "decision": shot["decision"], "reasons": shot.get("reasons", []),
                    "warnings": shot.get("warnings", []), "s": shot.get("s_mm"), "true_mm": turns * sc.pitch,
                    "move": ins["move_turns"], "state": ins["state"]})
        if verbose:
            tag = (f" <- injected {f}" if f else "") + (f" <- scene {ev}" if ev else "")
            print(f"    #{n:02d} {ins['title']:<26} {ins['action']:<16} {shot['decision']:<7} s={shot.get('s_mm')}{tag}")
            for r in shot.get("reasons", []):
                print(f"         reason: {r}")
            for r in shot.get("warnings", []):
                print(f"         note: {r}")
        if n == 1 and roi is not None:
            acts += S.set_roi(roi)
        run_actions(acts)
    return S, log


def check_whole_turns(log):
    # every capture step should be whole turns (except the correction after a retake): the operator only counts
    prev_bad = set()
    steps = []
    for x in log:
        if x["state"] == "capture" and x["n"] - 1 not in prev_bad and x["move"]:
            steps.append(x["move"])
        if x["decision"] == "reject":
            prev_bad.add(x["n"])
    frac = [q for q in steps if abs(q - round(q)) > 1e-9]
    check("every capture step is whole turns", steps and not frac, f"{len(steps)} steps, non-whole {frac}")


def test_closed_loop(out):
    print("\n[5] Full closed loop: medium scene (450-600 mm), rail really 1.23 mm per turn, 4 kinds of faults injected")
    sc = SynthScene(pitch_true=1.23)
    # even-grid planning ("auto"); with budget 17 this scene should reduce resolution, every 2 turns
    cfg = dict(DEFAULT_SETTINGS, budget=17, plan_mode="auto")
    folder = os.path.join(out, "session_medium")
    t0 = time.time()
    faults = {4: {"turns": 1}, 6: {"blur": 15}, 8: {"gain": 1.10}, 10: {"occlude": True}}
    S, log = run_session(sc, cfg, folder, faults, roi=sc.roi_for_objects())
    print(f"    took {time.time() - t0:.1f} s")
    sc_ = S.scout
    check("measured mm per turn ~ 1.23", abs(S.pitch - 1.23) < 0.005, f"{S.pitch:.4f}")
    check("scout depth range close to 450-600 mm", sc_["reliable"] and abs(sc_["z_near"] - 450) < 40 and abs(sc_["z_far"] - 600) < 60,
          f"{sc_['z_near']:.0f}-{sc_['z_far']:.0f} mm, {sc_['valid_frac'] * 100:.0f}% matched")
    p = S.plan
    check("plan: reduced resolution, 17 views every 2 turns", p.option == "reduce_res" and p.step_turns == 2 and p.n_views == 17,
          f"{p.option} long side {p.proc_long}, every {p.step_turns} turns, {p.n_views} views")

    def verdict(n, word):
        e = next(x for x in log if x["n"] == n)
        return e["decision"] == "reject" and any(word in r for r in e["reasons"]), e["reasons"]

    for n, word, label in ((4, "Position off", "one extra turn -> miscrank"), (6, "Sharpness", "shake -> blur"),
                           (8, "Brightness", "light switched -> lighting change"), (10, "chessboard", "board covered -> occlusion")):
        ok, why = verdict(n, word)
        check(label, ok, "; ".join(why))
    good = [x for x in log if not x["fault"]]
    wrong = [x for x in good if x["decision"] == "reject"]
    check("photos without injected faults are not rejected", not wrong, str([(x["n"], x["reasons"]) for x in wrong]))
    n_views = sum(1 for sh in S.shots if sh["decision"] == "accept")
    check("accepted views >= planned views", n_views >= p.n_views, f"{n_views} >= {p.n_views}")
    acc = [x for x in log if x["decision"] == "accept" and x["s"] is not None]
    err = max(abs(x["s"] - x["true_mm"]) for x in acc)
    check("position error of accepted photos < 0.15 mm", err < 0.15, f"max {err:.3f} mm")
    check_whole_turns(log)
    cons = S.review["cons"]
    print(f"    extra-view check: {S.review['why']}")
    print(f"    confidence {cons['conf_mean']:.2f}, ROI median depth {cons['z_median']:.0f} mm")
    check("ROI median depth within 450-600 mm", 450 <= cons["z_median"] <= 600)
    check("session.json / views.csv / capture_log.csv all written",
          all(os.path.exists(os.path.join(S.log_dir, n)) for n in ("session.json", "views.csv", "capture_log.csv")))

    # refocus: focused on the near and far layers the images differ, and the focused layer is sharper
    rf = S.review["refocus"]
    near, far = rf.refocus(rf.f / 450), rf.refocus(rf.f / 600)
    imwrite_unicode(os.path.join(out, "refocus_near.jpg"), near)
    imwrite_unicode(os.path.join(out, "refocus_far.jpg"), far)
    imwrite_unicode(os.path.join(out, "conf_vis.jpg"), cons["conf_vis"])
    imwrite_unicode(os.path.join(out, "depth_vis.jpg"), cons["depth_vis"])
    imwrite_unicode(os.path.join(out, "scout_disp.jpg"), S.scout["vis"])
    print(S.describe())
    return S


def test_sparse_triggers_reshoot(out):
    print("\n[6] Extra views: fixed spacing of 8 turns (too sparse). Automatic check only advises; extra views after "
          "pressing \"Check for extra views\"")
    sc = SynthScene()
    cfg = dict(DEFAULT_SETTINGS, plan_mode="fixed", fixed_step_turns=8)
    S, log = run_session(sc, cfg, os.path.join(out, "session_sparse0"), roi=sc.roi_for_objects(), verbose=False)
    print(f"    automatic: {S.review['why']}")
    check("fixed spacing adds no extra views automatically", S.state == "done" and len(log) == 5, f"{len(log)} photos")
    check("but the advice says the spacing exceeds delta_max", "delta_max" in S.review["why"])

    S, log = run_session(sc, cfg, os.path.join(out, "session_sparse"), roi=sc.roi_for_objects(), verbose=False,
                         press_review=True)
    extras = [S.targets[i]["mm"] / S.pitch for i in S.order if S.targets[i]["kind"] == "extra"]
    print(f"    manual: extra views at {[round(t, 2) for t in extras]} turns, {len(log)} photos in total")
    check("after the manual check the extra views are taken and the set completes", S.state == "done" and len(extras) > 0, str(extras))
    check("extra views in the middle between two existing views", all(abs(t % 8 - 4) < 0.3 for t in extras), str(extras))
    check("number of extra views within the limit", len(extras) <= cfg["reshoot_max_extra"])

    check("a completed set cannot be skipped again", S.finish() is not None)

    S, log = run_session(sc, cfg, os.path.join(out, "session_skip"), roi=sc.roi_for_objects(), verbose=False,
                         press_review=True, skip_extra=True)
    left = [S.targets[i]["mm"] for i in S.order if S.targets[i]["kind"] == "extra"]
    check("skipping the extra views finishes at once, untaken positions dropped", S.state == "done" and len(log) == 5 and not left,
          f"{len(log)} photos, extra views left {left}")


def test_robust(out):
    print("\n[12] Trouble on site (seen on 11/03): camera turns 0.4 deg during the scout, chessboard bumped 0.9 deg mid-capture")
    sc = SynthScene()
    cfg = dict(DEFAULT_SETTINGS, plan_mode="fixed", fixed_step_turns=4)
    events = {2: {"cam_rot": (0.0, 0.4, 0.0)}, 6: {"board_yaw": 0.9, "board_shift": (0.0, 0.0, 1.0)}}
    S, log = run_session(sc, cfg, os.path.join(out, "session_robust"), roi=sc.roi_for_objects(), events=events)
    check("camera turned during the scout -> detected, baseline from each end's own orientation", any("during the scout" in w for w in log[1]["warnings"]),
          "; ".join(log[1]["warnings"]))
    check("mm per turn from the scout baseline within 1%", abs(S.pitch_samples[0] / sc.pitch - 1) < 0.01,
          f"{S.pitch_samples[0]:.4f} (truth {sc.pitch}; assuming no rotation would be much shorter)")
    moved = [b["shot"] for b in S.board_moves]
    check("chessboard bumped -> detected at that photo and re-anchored", moved == [6], str(S.board_moves))
    check("the photo where the board was bumped is not rejected", log[5]["decision"] == "accept", "; ".join(log[5]["reasons"]))
    acc = [x for x in log if x["decision"] == "accept" and x["s"] is not None]
    err = max(abs(x["s"] - x["true_mm"]) for x in acc if x["n"] >= 6)
    # Re-anchoring combines two pose estimates. Keep its error below two-thirds of
    # the configured 0.30 mm position tolerance, allowing for OpenCV build differences.
    reanchor_tol_mm = cfg["pos_tol_mm"] * 2 / 3
    check("positions stay accurate after the board moved", err < reanchor_tol_mm,
          f"max {err:.4f} mm, tolerance {reanchor_tol_mm:.3f} mm")
    # the rotated scout end needs free PnP: ~0.1 deg orientation noise on synthetic photos gives a few tenths of a mm
    # (real photos are 4-5x less noisy)
    e2 = abs(log[1]["s"] - log[1]["true_mm"])
    check("error of the rotated scout end < 0.5 mm", e2 < 0.5, f"{e2:.3f} mm")
    check("no photo rejected by mistake", all(x["decision"] == "accept" for x in log),
          str([(x["n"], x["reasons"]) for x in log if x["decision"] != "accept"]))
    check_whole_turns(log)

    print("\n[13] Two turns short in the scout (30 counted as 32): mm per turn 6% low, corrected by the measured steps")
    sc = SynthScene()
    S, log = run_session(sc, cfg, os.path.join(out, "session_miscount"), {2: {"turns": -2}},
                         roi=sc.roi_for_objects(), verbose=False)
    print(f"    scout {S.pitch_samples[0]:.4f} -> after capture {S.pitch:.4f} mm per turn (truth {sc.pitch}), "
          f"samples {[round(v, 3) for v in S.pitch_samples]}")
    check("the scout estimate really is off", S.pitch_samples[0] < 0.96 * sc.pitch)
    check("after the measured updates mm per turn is within 1%", abs(S.pitch / sc.pitch - 1) < 0.01, f"{S.pitch:.4f}")
    later = [x for x in log[2:] if x["decision"] != "accept"]
    check("no repeated retakes because of the wrong pitch estimate", not later, str([(x["n"], x["reasons"]) for x in later]))
    acc = [x for x in log if x["decision"] == "accept" and x["s"] is not None]
    check("position measurement unaffected (< 0.15 mm)", max(abs(x["s"] - x["true_mm"]) for x in acc) < 0.15)


def test_projector(out):
    print("\n[14] Projected texture (synthetic E3): white weak-texture objects, projector off vs on (projector-on photo every other position)")
    import lf_export
    from lf_analysis import LightFieldStack
    res = {}
    for proj in (False, True):
        sc = SynthScene(weak=True)
        cfg = dict(DEFAULT_SETTINGS, plan_mode="fixed", fixed_step_turns=4, projector=proj, proj_every=2)
        # one extra turn before photo 4 (the projector-on photo at the scout end): the camera moved between the two;
        # this must be caught
        S, log = run_session(sc, cfg, os.path.join(out, f"session_proj{int(proj)}"),
                             {4: {"turns": 1}} if proj else None, roi=sc.roi_for_objects(), verbose=False)
        snap = lf_export.snapshot(S)
        v = snap["views_depth"]
        st = LightFieldStack([x[1] for x in v], [x[0] for x in v], [x[2] for x in v], snap["K"], snap["dist"],
                             snap["R0"], snap["u0"], 1000)
        D, _, rel, _ = lf_export.depth_volume(st, 300.0, 3000.0, weak_std=cfg["weak_tex_std"])
        x0, y0, x1, y1 = roi_box(sc.roi_for_objects(), (D.shape[1], D.shape[0]))
        Dr, rr = D[y0:y1, x0:x1], rel[y0:y1, x0:x1]
        # ground truth: three plates facing the camera at 450 / 520 / 600 mm; each pixel compared with the nearest
        err = np.min(np.abs(Dr[rr][:, None] - np.array(sc.depths)[None]) / np.array(sc.depths)[None], axis=1)
        res[proj] = {"S": S, "log": log, "views": len(v), "rel": float(rr.mean()),
                     "within2": float((err < 0.02).mean()) if err.size else 0.0,
                     "med": float(np.median(err) * 100) if err.size else float("nan")}
        r = res[proj]
        print(f"    projector {'on' if proj else 'off'}: {len(log)} photos, depth from {r['views']} views; reliable ROI depth {r['rel'] * 100:.0f}%, "
              f"of which {r['within2'] * 100:.0f}% within 2%, median error {r['med']:.2f}%")
    on, off = res[True], res[False]
    S = on["S"]
    n_pos = sum(1 for i in S.order if S._complete(i))
    n_on = sum(1 for sh in S.shots if sh.get("slot") == "on" and sh["decision"] == "accept")
    moved = next(x for x in on["log"] if x["n"] == 4)
    check("camera moved between projector-off and -on photos -> retake", moved["decision"] == "reject"
          and any("camera moved" in r for r in moved["reasons"]), "; ".join(moved["reasons"]))
    wrong = [x for x in on["log"] if not x["fault"] and x["decision"] != "accept"]
    check("projector mode completes, no false retakes", S.state == "done" and not wrong, str([(x["n"], x["reasons"]) for x in wrong]))
    check("projector-on photo every other position (both scout ends)", n_on == 2 + (n_pos - 2) // 2, f"{n_pos} positions, {n_on} projector-on photos")
    check("depth uses only projector-on photos", on["views"] == n_on, f"{on['views']} views")
    check("without projector the white objects have almost no reliable depth (reported honestly, no guessing)", off["rel"] < 0.2, f"{off['rel'] * 100:.0f}%")
    check("with projector reliable ROI depth > 80%", on["rel"] > 0.8, f"{on['rel'] * 100:.0f}%")
    check("with projector the depth is right: > 90% of pixels within 2%", on["within2"] > 0.9, f"{on['within2'] * 100:.0f}%")


def test_realsense(out):
    print("\n[15] Depth-camera comparison (synthetic): light field plus a \"depth camera\" next to the rail, registered via the chessboard and compared pixel by pixel")
    import json
    import lf_export
    import realsense_ref as RS
    sc = SynthScene()
    cfg = dict(DEFAULT_SETTINGS, plan_mode="fixed", fixed_step_turns=4)
    S, _ = run_session(sc, cfg, os.path.join(out, "session_rs"), roi=sc.roi_for_objects(), verbose=False)
    exp = os.path.join(out, "rs_lf_export")
    shutil.rmtree(exp, ignore_errors=True)
    lf_export.export(lf_export.snapshot(S), exp, progress=lambda s: None)
    check("light-field export contains depth.npz (depth data + chessboard pose)", os.path.exists(os.path.join(exp, "depth.npz")))
    # simulated depth camera: same scene (same random seed), 1280x720, 60 mm left of the rail start, turned 4 deg to
    # the right, 0.3% depth noise
    rs_sc = SynthScene(size=(1280, 720), f=920.0)
    pose = dict(turns=0.0, rot_deg=(0.0, -4.0, 0.0), offset_mm=-60.0)
    color = rs_sc.render(**pose)
    depth = rs_sc.depth_map(**pose)
    depth = depth * (1 + 0.003 * np.random.default_rng(5).standard_normal(depth.shape)).astype(np.float32)
    rs_dir = os.path.join(out, "rs_capture")
    shutil.rmtree(rs_dir, ignore_errors=True)
    os.makedirs(rs_dir)
    imwrite_unicode(os.path.join(rs_dir, "color.png"), color)
    np.save(os.path.join(rs_dir, "depth_mm.npy"), depth)
    K = rs_sc.K
    with open(os.path.join(rs_dir, "intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump({"fx": K[0, 0], "fy": K[1, 1], "ppx": K[0, 2], "ppy": K[1, 2], "coeffs": [0, 0, 0, 0, 0],
                   "width": 1280, "height": 720, "device": "synthetic"}, f)
    r = RS.compare(rs_dir, exp)
    check("chessboard found in the depth camera's colour image", r["rs_board_reproj_px"] < 1.0, f"reprojection {r['rs_board_reproj_px']:.2f} px")
    rb = r["realsense_on_board"]
    check("coordinates right: depth camera's own error on the chessboard plane < 0.5%", rb is not None and rb["median_abs_err_pct"] < 0.5,
          f"{rb['median_abs_err_pct']:.2f}%" if rb else "no points on the board")
    ro = r["roi"]
    check("light field and depth camera agree within 1% in the ROI (median)", ro.get("median_abs_err_pct", 99) < 1.0,
          f"{ro.get('median_abs_err_pct', float('nan')):.2f}%, within 2%: {ro.get('within_2pct', 0) * 100:.0f}%")
    check("enough pixels with depth from both methods", r["roi_valid_frac_both"] > 0.3, f"{r['roi_valid_frac_both'] * 100:.0f}%")
    cmp_dir = os.path.join(rs_dir, "compare_rs_lf_export")
    check("comparison figure, statistics and overlaid point cloud written",
          all(os.path.exists(os.path.join(cmp_dir, f)) for f in ("compare.png", "stats.json", "realsense_in_lf.ply")))


def test_adaptive(out):
    print("\n[16] Adaptive view selection: next position from the views so far, stop when the analysis says enough")
    sc = SynthScene(pitch_true=1.23)
    cfg = dict(DEFAULT_SETTINGS, plan_mode="adaptive")
    faults = {4: {"turns": 1}, 6: {"blur": 15}, 8: {"gain": 1.10}, 10: {"occlude": True}}
    t0 = time.time()
    S, log = run_session(sc, cfg, os.path.join(out, "session_adaptive"), faults, roi=sc.roi_for_objects(),
                         verbose=False)
    print(f"    took {time.time() - t0:.1f} s")
    pos = S._adapt_positions()
    gaps = np.diff(pos)
    p = S.plan
    print(f"    {len(pos)} views (an even grid would need {p.n_views}), positions "
          f"{' '.join(f'{v:.1f}' for v in pos)}")
    print(f"    stop: {S.adapt_stop}")
    check("adaptive mode active", S.adaptive and S.state == "done")
    first = next(h for h in S.adapt_hist if "choice_mm" in h)
    check("first choice after the scout is the middle of the rail", abs(first["choice_mm"] - S.rail.baseline / 2) <= S.pitch,
          f"{first['choice_mm']:.2f} of {S.rail.baseline:.2f} mm")
    for n, word, label in ((4, "Position off", "one extra turn -> miscrank"), (6, "Sharpness", "shake -> blur"),
                           (8, "Brightness", "light switched -> lighting change"), (10, "chessboard", "board covered -> occlusion")):
        e = next(x for x in log if x["n"] == n)
        check("adaptive: " + label, e["decision"] == "reject" and any(word in r for r in e["reasons"]), "; ".join(e["reasons"]))
    wrong = [x for x in log if not x["fault"] and x["decision"] == "reject"]
    check("adaptive: photos without faults are not rejected", not wrong, str([(x["n"], x["reasons"]) for x in wrong]))
    acc = [x for x in log if x["decision"] == "accept" and x["s"] is not None]
    check("adaptive: position error < 0.15 mm", max(abs(x["s"] - x["true_mm"]) for x in acc) < 0.15)
    check_whole_turns(log)
    dmax = S.adapt_hist[-1]["delta_max_mm"]
    check("stops by itself, with fewer views than the even grid and no gap over 2x delta_max",
          S.adapt_stop and len(pos) < p.n_views and gaps.max() <= cfg["adaptive_relax"] * 1.05 * dmax + 1e-6,
          f"{len(pos)} < {p.n_views}, widest gap {gaps.max():.2f} mm, delta_max {dmax:.2f} mm")
    check("spacing is even (whole-turn coarse-to-fine split)", gaps.max() - gaps.min() < 1.5 * S.pitch,
          f"gaps {gaps.min():.2f}-{gaps.max():.2f} mm")
    check("one decision per view, each with its reason",
          len(S.adapt_hist) == len(pos) - 1 and all("why" in h or "stop" in h for h in S.adapt_hist),
          f"{len(S.adapt_hist)} decisions for {len(pos)} views")
    check("the final check only reports the adaptive stop", S.review and S.review["why"].startswith("adaptive selection"),
          S.review["why"] if S.review else "")
    n_medium = len(pos)

    sc = SynthScene(pitch_true=1.25, depths=(560, 580, 600))
    S, log = run_session(sc, cfg, os.path.join(out, "session_adaptive_shallow"), roi=sc.roi_for_objects(), verbose=False,
                         fail_decide=3)
    pos = S._adapt_positions()
    print(f"    shallow scene: {len(pos)} views; stop: {S.adapt_stop}")
    check("shallow scene (560-600 mm) needs fewer views than the medium one", len(pos) < n_medium, f"{len(pos)} vs {n_medium}")
    check("every gap within the limit there", "within the sampling limit" in (S.adapt_stop or ""), S.adapt_stop)
    check("a failed analysis does not hang the set (falls back to the positions alone)",
          S.state == "done" and any("Background job failed" in e[2] for e in S.events))

    sc = SynthScene(weak=True)
    S, log = run_session(sc, cfg, os.path.join(out, "session_adaptive_weak"), roi=sc.roi_for_objects(), verbose=False)
    pos = S._adapt_positions()
    print(f"    weak texture: {len(pos)} views; stop: {S.adapt_stop}")
    check("weak texture: stops with fewer views than the grid and recommends the projector",
          len(pos) < S.plan.n_views and "projector" in (S.adapt_stop or ""), f"{len(pos)} views, grid {S.plan.n_views}")


def test_real_cr3(out):
    print("\n[10] Real CR3 (the calibration photos): reading must match the calibration geometry")
    import glob
    calib_dir = os.path.join(DATA_DIR, "calibration data")
    raw_json = os.path.join(CALIB_DIR, "r50_intrinsics_raw.json")
    files = sorted(glob.glob(os.path.join(calib_dir, "*.CR3")))
    if len(files) < 3 or not os.path.exists(raw_json):
        print("    no calibration CR3 or r50_intrinsics_raw.json, skipped")
        return
    intr = Intrinsics.load(raw_json)
    cfg = dict(DEFAULT_SETTINGS, board_cols=int(intr_board(raw_json)[0]), board_rows=int(intr_board(raw_json)[1]),
               square_mm=float(intr_board(raw_json)[2]))
    for p in (files[0], files[len(files) // 2], files[-1]):
        m = measure_photo(p, intr, cfg)
        name = os.path.basename(p)
        check(f"{name} read and chessboard found", m.ok and m.board_ok,
              m.msg or f"{m.how} {m.work_size[0]}x{m.work_size[1]}, {m.t_analysis:.2f} s")
        if m.board_ok:
            check(f"{name} reprojection < 1.5 px (reading matches calibration)", m.reproj_px < 1.5, f"{m.reproj_px:.2f} px")
    wrong = Intrinsics(intr.K, intr.dist, intr.size, "jpg", True)
    m = measure_photo(files[0], wrong, cfg)
    check("CR3 with JPEG intrinsics is rejected with a clear message", (not m.ok) and "geometry does not match" in m.msg, m.msg[:60])
    sc = SynthScene()
    p = os.path.join(out, "mismatch.JPG")
    sc.save(p, sc.render(0))
    m = measure_photo(p, intr, dict(DEFAULT_SETTINGS))
    check("JPEG with RAW intrinsics is rejected too", (not m.ok) and "geometry does not match" in m.msg, m.msg[:60])

    real = data_folder("real time A")
    # 实拍 CR3 已从「一张照片一个时间戳子文件夹」提到组目录本层。
    # 旧写法 real/*/*.CR3 会把每一张再套进 2026110319_58_13 这样的目录里，整理之后匹配不到任何文件。
    # 标定集本来就在 calibration data/*.CR3，这里与它一致，只认组目录下的 CR3，不把 _lf_log 里的导出文件算进来。
    seq = sorted(glob.glob(os.path.join(real, "*.CR3")), key=os.path.basename)
    if len(seq) < 11 or not os.path.exists(os.path.join(real, "_lf_log", "session.json")):
        print("    no real capture sequence in data, skipped")
        return

    print("\n[11] Real run of 11/03 (33 photos): message for a wrong chessboard size; re-analysis of the whole set")
    wrong_cfg = dict(cfg, board_cols=9, board_rows=6, square_mm=25.0)
    folder = os.path.join(out, "session_real_wrong")
    shutil.rmtree(folder, ignore_errors=True)
    S = CaptureSession(folder, wrong_cfg, intr)
    m = measure_photo(seq[0], intr, wrong_cfg)
    check("9x6 not found -> recognized as 11x8", m.board_hint == (11, 8), str(m.board_hint))
    S.handle(m)
    check("the message says the setting is wrong, not the exposure", "11x8" in S.shots[-1]["reasons"][0] and S.instr["action"] == "Fix the chessboard settings first",
          S.shots[-1]["reasons"][0])
    check("no \"Accept\" button for such a photo", not S.can_force_last())
    check("forcing the accept explains why instead of failing silently", S.force_accept_last()[0] is not None)

    # run the whole set again in capture order (as lf_export --reanalyze does); output in the test folder, user data
    # untouched
    import lf_export
    exp = os.path.join(out, "real_export")
    shutil.rmtree(exp, ignore_errors=True)
    snap, _ = lf_export.reanalyze(real, exp, progress=lambda s: print("    " + s))
    S = snap["session"]
    sh = {s["file"]: s for s in S.shots}
    p0 = S.pitch_samples[0]
    check("scout: 0.4 deg camera rotation found, each end with its own orientation (old version: 1.11 mm/turn)",
          1.24 < p0 < 1.33 and "own orientation" in (S.shots[1].get("method") or ""), f"{p0:.4f} mm/turn, {S.shots[1].get('method')}")
    moved = [b["file"] for b in S.board_moves]
    check("photo 9 (0038): chessboard bumped 0.9 deg -> detected and re-anchored", "2026_11_03_0038.CR3" in moved, str(moved))
    diffs = [abs(s["scene_diff_mm"]) for s in S.shots if s.get("scene_diff_mm") is not None and not s.get("reanchored")]
    check("on the other photos chessboard and scene positions agree (< 0.3 mm)", diffs and max(diffs) < 0.3, f"max difference {max(diffs):.3f} mm")
    rots = sorted(s["cam_rot_deg"] for s in S.shots[2:] if s.get("cam_rot_deg") is not None)
    check("camera rotation noise from the scene is small (median < 0.05 deg)", rots[len(rots) // 2] < 0.05, f"median {rots[len(rots) // 2]:.3f} deg")
    res = lf_export.export(snap, exp, progress=lambda s: None)
    r = res["summary"]["roi_refocus_sharpness_vs_single"]
    check("refocused with the new positions, ROI sharpness >= 60% of a single photo (old alignment: 35%)", r is not None and r >= 0.6, f"{r * 100:.0f}%")
    want = ("refocus_sweep.gif", "parallax.gif", "depth.png", "panel.png", "epi.png", "timeline.png", "pointcloud.ply")
    check("all export files present", all(os.path.exists(os.path.join(exp, f)) for f in want),
          str([f for f in want if not os.path.exists(os.path.join(exp, f))]))
    z = res["summary"]["roi_depth_mm"]
    check("ROI (headphones) depth within 0.6-1.0 m", 600 < z < 1000, f"{z:.0f} mm")
    bc = res["summary"]["board_depth_check"]
    check("A: depth error on the chessboard < 0.5% (48 depth planes gave 2.1%)", bc and bc["median_abs_err_pct"] < 0.5,
          f"{bc['median_abs_err_pct']:.2f}%, bias {bc['bias_mm']:+.1f} mm" if bc else "not computed")

    realB = data_folder("real time B")
    if not os.path.exists(os.path.join(realB, "_lf_log", "session.json")):
        print("    no real run B, skipped")
        return
    print("\n[11b] Real run B (umbrella, 17 photos with the new version): depth accuracy; far wall in the ROI must not mislead the planner")
    import json
    from lf_analysis import scout_disparity
    snapB, _ = lf_export._snapshot_from_log(realB)
    sB = lf_export.export(snapB, os.path.join(out, "real_export_B"), progress=lambda s: None)["summary"]
    bc = sB["board_depth_check"]
    check("B: depth error on the chessboard < 0.5% (was 2.5%)", bc and bc["median_abs_err_pct"] < 0.5,
          f"{bc['median_abs_err_pct']:.2f}%, bias {bc['bias_mm']:+.1f} mm" if bc else "not computed")
    check("B: per-tile best focus, ROI sharpness >= 60% of a single photo", (sB["roi_best_focus_sharpness_vs_single"] or 0) >= 0.6,
          f"{(sB['roi_best_focus_sharpness_vs_single'] or 0) * 100:.0f}% (whole ROI at one focus distance: "
          f"{sB['roi_refocus_sharpness_vs_single'] * 100:.0f}%)")
    with open(os.path.join(realB, "_lf_log", "session.json"), "r", encoding="utf-8") as f:
        dB = json.load(f)
    cfgB = dict(DEFAULT_SETTINGS, **{k: dB["settings"][k] for k in ("board_cols", "board_rows", "square_mm")},
                scene_check=False)
    shots = sorted(dB["shots"], key=lambda s_: s_["id"])
    m0, m1 = (measure_photo(lf_export._find(realB, dict(sh, path="")), intr, cfgB) for sh in shots[:2])
    R_rel = m1.R @ m0.R.T
    sc = scout_disparity(m0.preview, m1.preview, m0.preview_K, m0.dist, R_rel, m1.tvec - R_rel @ m0.tvec,
                         tuple(dB["roi"]), cfgB)
    check("B: the far wall (2.7 m) seen in the ROI no longer counts in the depth range", sc["reliable"] and sc["z_far"] < 1200,
          f"{sc['z_near']:.0f}-{sc['z_far']:.0f} mm, {sc.get('bg_frac', 0) * 100:.0f}% of pixels excluded (old: 392-2746 mm)")
    p = plan_capture(sc["d_lo"], sc["d_hi"], dB["rail"]["baseline_mm"], dB["pitch_mm_per_turn"], 32, cfgB)
    check("B: with budget 33, every turn over the whole travel (old: every 2 turns, 3.5x undersampled)",
          p.step_turns == 1 and p.n_views == 33 and p.delta_max_mm > 1.0,
          f"{OPTION_NAMES[p.option]}, every {p.step_turns} turns, {p.n_views} views, delta_max {p.delta_max_mm:.2f} mm")


def intr_board(raw_json):
    import json
    with open(raw_json, "r", encoding="utf-8") as f:
        b = json.load(f)["board"]
    return b["cols"], b["rows"], b["square_mm"]


def test_log_locked(out):
    print("\n[9] Locked log files: must not stop the capture, filled in once unlocked")
    folder = os.path.join(out, "session_locked")
    shutil.rmtree(folder, ignore_errors=True)
    S = CaptureSession(folder, dict(DEFAULT_SETTINGS), Intrinsics.approx())
    S.save()
    # POSIX can replace an open file; inject the Windows sharing failure at the write boundary.
    with patch("lf_analysis.os.replace", side_effect=PermissionError("session file is in use")) as replace_file:
        S.save()
    check("attempted to update session.json without raising", replace_file.called)
    check("a message is shown", any("session.json" in e[2] and "in use" in e[2] for e in S.events))
    S.state = "done"
    S.save()
    with open(S.json_path, "r", encoding="utf-8") as f:
        check("written once unlocked", '"state": "done"' in f.read())

    good = S.csv_path
    S.csv_path = folder                                 # a folder as path always fails, like a CSV locked by Excel
    S._csv_write({"id": 1, "file": "A.JPG"})
    check("CSV rows kept while it cannot be written", len(S._csv_backlog) == 1)
    S.csv_path = good
    S._csv_write({"id": 2, "file": "B.JPG"})
    with open(good, "r", encoding="utf-8-sig") as f:
        text = f.read()
    check("both rows filled in once unlocked", not S._csv_backlog and "A.JPG" in text and "B.JPG" in text)


def test_weak_texture(out):
    print("\n[7] Weak texture: white objects should get a projector suggestion; the planner falls back or uses only edges for a correct range")
    sc = SynthScene(weak=True)
    cfg = dict(DEFAULT_SETTINGS)
    S, _ = run_session(sc, cfg, os.path.join(out, "session_weak"), roi=sc.roi_for_objects(), verbose=False)
    ratio = S.texture["weak_ratio"]
    check("weak-texture share above the threshold", ratio > cfg["weak_tex_ratio"], f"{ratio * 100:.0f}%")
    check("the events suggest the projector", any("projector" in e[2] for e in S.events))
    sc_ = S.scout
    detail = (f"{S.plan.option}, textured pixels {sc_['textured_frac'] * 100:.0f}%, "
              f"depth {sc_.get('z_near', 0):.0f}-{sc_.get('z_far', 0):.0f} mm")
    check("the disparity range is not a value filled in by smoothing", S.plan.option == "fallback" or 400 < sc_["z_near"] < 520, detail)

    print("\n[8] Flat-coloured ROI: with no texture at all, fall back to even spacing within budget")
    from lf_analysis import scout_disparity
    img = np.full((667, 1000, 3), 200, np.uint8)
    K = np.array([[800.0, 0, 499.5], [0, 800, 333], [0, 0, 1]])
    res = scout_disparity(img, img.copy(), K, np.zeros(5), np.eye(3), np.array([-40.0, 0, 0]), (0.3, 0.3, 0.7, 0.7), cfg)
    check("judged unreliable", not res["reliable"], res["msg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = args.out or tempfile.mkdtemp(prefix="lf_test_")
    os.makedirs(out, exist_ok=True)
    for sub in ("session_medium", "session_sparse", "session_sparse0", "session_skip", "session_weak",
                "session_robust", "session_miscount", "session_proj0", "session_proj1", "session_rs", "session_adaptive",
                "session_adaptive_shallow", "session_adaptive_weak"):
        shutil.rmtree(os.path.join(out, sub), ignore_errors=True)
    print(f"Test output: {out}")
    tests = {"planner": test_planner, "calib": lambda: test_calibration(out), "pose": lambda: test_pose(out),
             "watch": lambda: test_watcher(out), "loop": lambda: test_closed_loop(out),
             "sparse": lambda: test_sparse_triggers_reshoot(out), "weak": lambda: test_weak_texture(out),
             "lock": lambda: test_log_locked(out), "robust": lambda: test_robust(out),
             "projector": lambda: test_projector(out), "realsense": lambda: test_realsense(out),
             "cr3": lambda: test_real_cr3(out),
             "adaptive": lambda: test_adaptive(out)}
    for name, fn in tests.items():
        if not args.only or name in args.only.split(","):
            fn()
    print(f"\nPassed {len(PASS)}, failed {len(FAIL)}")
    for name in FAIL:
        print(f"  FAILED: {name}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
