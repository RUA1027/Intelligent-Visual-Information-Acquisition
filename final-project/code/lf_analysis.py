# -*- coding: utf-8 -*-
"""
Light-field closed-loop capture - online analysis core (no GUI, testable on its own)

  measure_photo()     each new photo: read -> find the background chessboard -> pose -> sharpness / brightness
  RailFrame           rail coordinate defined by the camera centres of the two scout photos: position s (mm)
  scout_disparity()   epipolar rectification + SGBM of the two scout photos: disparity range of the ROI
  plan_capture()      the planner of guide section 6: disparity range -> how many photos, how many turns per step
  LightFieldStack     rectify a set of views to one orientation: correspondence confidence, extra views, refocusing
  CaptureSession      the capture state machine: scout -> plan -> guided capture -> per-photo checks -> extra views
                      position = chessboard PnP, checked independently by scene tracking (lf_scene), which can tell
                      "the camera turned" from "the board moved"
The GUI lf_capture_gui.py only displays and receives photos; every decision is made here.
"""

import csv
import json
import math
import os
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from lf_common import (JPEG_EXTS, LOG_DIRNAME, board_object_points, find_board, guess_board_size, kind_of, load_photo,
                       outer_corner_polygon, read_exif, scale_intrinsics)
from lf_scene import SceneTracker, scene_features

# sRGB code value -> linear luminance. A 3% brightness change refers to light intensity, compared in linear space
SRGB_TO_LINEAR = np.array([v / 255 / 12.92 if v / 255 <= 0.04045 else ((v / 255 + 0.055) / 1.055) ** 2.4
                           for v in range(256)], np.float32)


# ====================================================================== 1. Per-photo measurement
@dataclass
class Measurement:
    path: str
    raw_path: str = ""
    ok: bool = False
    msg: str = ""
    how: str = ""
    work_size: tuple = (0, 0)
    K: object = None              # intrinsics at working resolution
    dist: object = None
    corners: object = None        # corners at working resolution (N,1,2)
    rvec: object = None
    tvec: object = None
    R: object = None              # chessboard -> camera rotation (free PnP)
    reproj_px: float = float("nan")
    sharp: float = float("nan")   # sharpness: Tenengrad
    sharp_where: str = ""
    bright: float = float("nan")  # mean linear luminance
    bright_where: str = ""
    preview: object = None        # small colour image (long side cache_long) for display, planning and refocusing
    preview_K: object = None
    t_analysis: float = 0.0
    exif: dict = field(default_factory=dict)
    board_hint: object = None     # actual inner-corner count when the configured size fails but another fits
    scene_pts: object = None      # background scene features (undistorted preview pixels, chessboard masked out)
    scene_desc: object = None

    @property
    def name(self):
        return os.path.basename(self.path)

    @property
    def board_ok(self):
        return self.R is not None

    def corners_in_preview(self):
        if self.corners is None or self.preview is None:
            return None
        s = self.preview.shape[1] / self.work_size[0]
        return (self.corners.reshape(-1, 2) + 0.5) * s - 0.5


def tenengrad(gray):
    # sharpness = mean squared Sobel gradient. When the image blurs, strong edges fade and this drops fast
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def measure_photo(path, intr, cfg, raw_path=""):
    """Measurement that does not depend on the session state; runs in a background thread."""
    t0 = time.perf_counter()
    m = Measurement(path=path, raw_path=raw_path)
    kind = kind_of(path)
    if intr.calibrated and intr.source != kind:
        # CR3 decoding and in-camera JPEGs differ in distortion (one RAW calibration used on JPEGs gives 3-10x the
        # reprojection error); with intrinsics and photo format mismatched the position is wrong. Refuse clearly
        names = {"raw": "CR3", "jpg": "JPEG"}
        m.msg = (f"This photo is {names[kind]}, but the intrinsics were calibrated on {names.get(intr.source, intr.source)}; "
                 f"the geometry does not match. "
                 f"Switch to r50_intrinsics_{kind}.json in Details -> Settings")
        return m
    img, err = None, None
    # during a WiFi transfer a CR3 may pause and look complete; if it cannot be read, wait and retry
    for attempt in range(3 if kind == "raw" else 1):
        try:
            img, m.how = load_photo(path, cfg["pose_long"])
            break
        except Exception as e:
            err = e
            time.sleep(1.0)
    if img is None:
        m.msg = f"Cannot read the photo: {err}" if err else "Cannot read the photo (still transferring or damaged?)"
        return m

    h, w = img.shape[:2]
    if max(h, w) > 1.5 * cfg["pose_long"]:   # full-size JPEG etc.: shrink to the processing resolution
        s = cfg["pose_long"] / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    m.work_size = (w, h)
    try:
        m.K, m.dist = intr.for_size((w, h))
    except ValueError as e:
        m.msg = str(e)
        return m

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pattern = (int(cfg["board_cols"]), int(cfg["board_rows"]))
    corners = find_board(gray, pattern, cfg["detect_long"])
    if corners is not None:
        obj = board_object_points(*pattern, cfg["square_mm"])
        ok, rvec, tvec = cv2.solvePnP(obj, corners, m.K, m.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            proj, _ = cv2.projectPoints(obj, rvec, tvec, m.K, m.dist)
            m.reproj_px = float(np.sqrt(np.mean(np.sum((proj - corners) ** 2, axis=2))))
            m.corners, m.rvec, m.tvec = corners, rvec.reshape(3), tvec.reshape(3)
            m.R = cv2.Rodrigues(rvec)[0]
    else:
        m.board_hint = guess_board_size(gray, pattern)

    # sharpness and brightness are measured on the background chessboard: it is the same board in every photo and
    # parallax hardly changes its content,
    # and blur from camera shake affects the whole image, so it shows on the board too. Without a board use the centre.
    if m.corners is not None:
        poly = outer_corner_polygon(m.corners, pattern)
        x0, y0 = np.floor(poly.min(0)).astype(int)
        x1, y1 = np.ceil(poly.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        sub = gray[y0:y1, x0:x1]
        mask = np.zeros(sub.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(poly - [x0, y0]).astype(np.int32), 1)
        m.sharp = tenengrad(sub)
        m.bright = float(SRGB_TO_LINEAR[sub][mask > 0].mean())
        m.sharp_where = m.bright_where = "chessboard"
    else:
        sub = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        m.sharp = tenengrad(sub)
        m.bright = float(SRGB_TO_LINEAR[gray].mean())
        m.sharp_where, m.bright_where = "image centre", "whole image"

    s = min(1.0, cfg["cache_long"] / max(h, w))
    pw, ph = round(w * s), round(h * s)
    m.preview = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    m.preview_K = scale_intrinsics(m.K, (w, h), (pw, ph))
    if cfg["scene_check"]:
        # feature points for scene tracking: the board may move and is not scene, so it is masked out
        pv = m.corners_in_preview()
        poly = outer_corner_polygon(pv.reshape(-1, 1, 2), pattern) if pv is not None else None
        m.scene_pts, m.scene_desc = scene_features(m.preview, m.preview_K, m.dist, poly)
    if os.path.splitext(path)[1].lower() in JPEG_EXTS:
        m.exif = read_exif(path)
    m.ok = True
    m.t_analysis = time.perf_counter() - t0
    return m


def roi_box(roi, size):
    # roi is normalized (x0, y0, x1, y1); convert to an integer pixel box for an image of the given size
    w, h = size
    x0, y0, x1, y1 = roi
    bx0, by0 = int(np.clip(round(x0 * w), 0, w - 1)), int(np.clip(round(y0 * h), 0, h - 1))
    bx1, by1 = int(np.clip(round(x1 * w), bx0 + 1, w)), int(np.clip(round(y1 * h), by0 + 1, h))
    return bx0, by0, bx1, by1


def local_std(gray, win=11):
    g = gray.astype(np.float32)
    mu = cv2.boxFilter(g, -1, (win, win))
    mu2 = cv2.boxFilter(g * g, -1, (win, win))
    return np.sqrt(np.maximum(mu2 - mu * mu, 0))


def roi_quality(preview, roi, cfg):
    """Inside the ROI: over-exposed share and weak-texture share (local std < weak_tex_std)."""
    h, w = preview.shape[:2]
    x0, y0, x1, y1 = roi_box(roi, (w, h)) if roi else (0, 0, w, h)
    sub = preview[y0:y1, x0:x1]
    overexp = float((sub.max(axis=2) >= 250).mean())
    weak = local_std(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)) < cfg["weak_tex_std"]
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x0:x1] = weak[y0:y1, x0:x1]
    return {"overexp": overexp, "weak_ratio": float(weak[y0:y1, x0:x1].mean()), "weak_mask": mask}


# ====================================================================== 2. Pose and rail coordinate
def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def average_rotation(Rs):
    # add the rotation matrices and project back to the nearest rotation with SVD (chordal mean)
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def _translation_system(corners, obj, K, dist, R):
    # camera coordinates X = R*P + t, normalized image point x = X/Z, rearranged into a linear system A*t = b:
    #     tx - x·tz = x·(RP)z - (RP)x
    #     ty - y·tz = y·(RP)z - (RP)y
    xn = cv2.undistortPoints(corners.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    RP = obj.astype(np.float64) @ R.T
    n = len(xn)
    A = np.zeros((2 * n, 3))
    b = np.zeros(2 * n)
    A[0::2, 0], A[0::2, 2], b[0::2] = 1, -xn[:, 0], xn[:, 0] * RP[:, 2] - RP[:, 0]
    A[1::2, 1], A[1::2, 2], b[1::2] = 1, -xn[:, 1], xn[:, 1] * RP[:, 2] - RP[:, 1]
    return A, b


def translation_fixed_R(corners, obj, K, dist, R):
    """Solve only the translation t (3 unknowns) for a known orientation R.
    The rail is a pure translation, so the orientation should not change. In free PnP "the camera moved a bit" and
    "the camera turned a bit" look alike and their errors couple; fixing the orientation removes that coupling."""
    A, b = _translation_system(corners, obj, K, dist, R)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def rail_position_1d(corners, obj, K, dist, R, rail):
    """The camera can only move along the rail, so solve 1 unknown: the rail coordinate s.
    C = C0 + s*u, t = -R*C = t0 + s*g with t0 = -R*C0, g = -R*u; inserted into A*t = b:
        (A·g)·s = b - A·t0
    With the board at one side of the image, its depth (the least accurate direction) crosses the rail at an angle;
    solving the 3D t and projecting onto the rail leaks depth error into s; solving s directly avoids that path."""
    A, b = _translation_system(corners, obj, K, dist, R)
    Ag = A @ (-R @ rail.u)
    return float(Ag @ (b - A @ (-R @ rail.C0)) / (Ag @ Ag))


def camera_center(R, t):
    # camera centre in chessboard coordinates: C = -R^T t
    return -R.T @ np.asarray(t, np.float64).reshape(3)


class RailFrame:
    """Rail coordinate: origin = camera centre of the first scout photo, direction u = towards the second.
    Position of any photo s = (C - C0)*u (mm); distance from the rail line = length of the perpendicular part."""

    def __init__(self, R_ref, C0, C1, total_turns):
        self.R_ref = R_ref
        self.C0 = np.asarray(C0, np.float64)
        d = np.asarray(C1, np.float64) - self.C0
        self.baseline = float(np.linalg.norm(d))
        self.u = d / self.baseline
        self.pitch = self.baseline / total_turns       # measured mm per turn
        self.u_cam = R_ref @ self.u                    # rail direction in camera coordinates

    def position(self, C):
        d = np.asarray(C, np.float64) - self.C0
        s = float(d @ self.u)
        return s, float(np.linalg.norm(d - s * self.u))

    def to_dict(self):
        return {"baseline_mm": self.baseline, "pitch_mm_per_turn": self.pitch,
                "u_board": self.u.tolist(), "u_cam": self.u_cam.tolist(), "C0_board": self.C0.tolist(),
                "R_ref": self.R_ref.tolist()}


# ====================================================================== 3. Scout: disparity range of the two ends
def scout_disparity(img1, img2, K, dist, R_rel, T_rel, roi, cfg):
    """img1/img2: previews of the two scout photos (same size); K: intrinsics at that size.
    (R_rel, T_rel): relative pose from camera 1 to camera 2, X2 = R*X1 + T.
    Returns the 2nd / 98th percentile disparity in the ROI (at processing resolution proc_long) and a visualization."""
    h, w = img1.shape[:2]
    s = min(1.0, cfg["match_long"] / max(h, w))
    size = (int(round(w * s)), int(round(h * s)))
    Km = scale_intrinsics(K, (w, h), size)
    g1 = cv2.resize(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    g2 = cv2.resize(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)

    # epipolar rectification (as in Lab4): both images to one orientation, correspondences differ only horizontally
    R1r, R2r, P1, P2, _, _, _ = cv2.stereoRectify(Km, dist, Km, dist, size, R_rel,
                                                  np.asarray(T_rel, np.float64).reshape(3, 1),
                                                  flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    r1 = cv2.remap(g1, *cv2.initUndistortRectifyMap(Km, dist, R1r, P1, size, cv2.CV_32FC1), cv2.INTER_LINEAR)
    r2 = cv2.remap(g2, *cv2.initUndistortRectifyMap(Km, dist, R2r, P2, size, cv2.CV_32FC1), cv2.INTER_LINEAR)

    # search range from the real focal length and baseline: objects down to min_depth_mm. A fixed value would not be
    # enough for longer baselines
    nd = int(math.ceil(float(P1[0, 0]) * np.linalg.norm(T_rel) / cfg["min_depth_mm"] / 16) * 16)
    nd = int(np.clip(nd, 64, 512))
    bs = 5
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * bs * bs,
                                 P2=32 * bs * bs, disp12MaxDiff=1, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def match(left, right):
        # SGBM gives no result in the leftmost nd columns; pad nd columns on the left first so objects there survive
        pl = cv2.copyMakeBorder(left, 0, 0, nd, 0, cv2.BORDER_REPLICATE)
        pr = cv2.copyMakeBorder(right, 0, 0, nd, 0, cv2.BORDER_REPLICATE)
        return sgbm.compute(pl, pr)[:, nd:]

    # SGBM wants the "left" image first. P2[0,3] < 0 means image 2 is to the right of image 1, so image 1 is left;
    # otherwise flip both horizontally so image 1 becomes the left one, and flip back - the disparity map always
    # stays in image 1 coordinates
    if P2[0, 3] < 0:
        raw = match(r1, r2)
    else:
        raw = cv2.flip(match(cv2.flip(r1, 1), cv2.flip(r2, 1)), 1)
    disp = raw.astype(np.float32) / 16.0
    # SGBM's smoothness term "fills" disparity from edges into textureless areas; filled values are not
    # measurements, so the disparity range only uses textured, successfully matched pixels
    valid = disp > 0.5
    textured = local_std(r1) >= cfg["weak_tex_std"]

    if roi:
        pts = np.array([[roi[0], roi[1]], [roi[2], roi[1]], [roi[2], roi[3]], [roi[0], roi[3]]]) * [w, h]
        pts = (pts + 0.5) * s - 0.5
        rp = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), Km, dist, R=R1r, P=P1).reshape(-1, 2)
        x0, y0 = np.clip(np.floor(rp.min(0)).astype(int), 0, [size[0] - 1, size[1] - 1])
        x1, y1 = np.clip(np.ceil(rp.max(0)).astype(int), [x0 + 1, y0 + 1], size)
    else:
        x0, y0, x1, y1 = 0, 0, size[0], size[1]
    sub, vsub, tsub = disp[y0:y1, x0:x1], valid[y0:y1, x0:x1], textured[y0:y1, x0:x1]
    vals = sub[vsub & tsub]
    frac = float((vsub & tsub).sum() / max(int(tsub.sum()), 1))     # matched share of the textured pixels
    f_rect, B = float(P1[0, 0]), float(np.linalg.norm(T_rel))
    res = {"valid_frac": frac, "textured_frac": float(tsub.mean()), "baseline_mm": B, "match_size": size,
           "num_disp": nd, "reliable": False, "msg": "", "roi_rect": (int(x0), int(y0), int(x1), int(y1))}
    if vals.size < 200 or frac < cfg["min_valid_frac"]:
        res["msg"] = (f"Only {tsub.mean() * 100:.0f}% of the ROI is textured and {frac * 100:.0f}% of that matched "
                      f"(texture too weak, over-exposed or occluded); the disparity range is not reliable")
        lo = hi = None
    else:
        # A rectangular ROI always catches some far background through gaps in the objects. Few pixels (about 13% in
        # run B), but they pull the disparity minimum to the wall,
        # and the planner then thinks the scene is deep and asks for much smaller spacing. So pixels more than twice
        # as far as the ROI median are left out of planning
        core = vals[vals >= 0.5 * float(np.median(vals))]
        res["bg_frac"] = float(1 - core.size / vals.size)
        if core.size >= 200:
            vals = core
        lo, hi = (float(v) for v in np.percentile(vals, [2, 98]))
        k = cfg["proc_long"] / max(size)
        res.update(reliable=True, d_lo=lo * k, d_hi=hi * k, d_lo_match=lo, d_hi_match=hi,
                   z_near=f_rect * B / max(hi, 1e-3), z_far=f_rect * B / max(lo, 1e-3))
        if hi >= nd - 2:
            res["msg"] = "Disparity hits the search limit: the ROI may be nearer than min_depth_mm (lower it in the settings file)"

    # visualization: ROI coloured by disparity, outside darkened
    a, b = (lo, hi) if lo is not None else (0.0, float(nd))
    norm = np.clip((disp - a) / max(b - a, 1e-3) * 255, 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    vis[~valid] = 0
    dim = (vis * 0.35).astype(np.uint8)
    dim[y0:y1, x0:x1] = vis[y0:y1, x0:x1]
    cv2.rectangle(dim, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), (0, 255, 255), 1)
    res["vis"] = dim
    return res


# ====================================================================== 4. Planner (guide section 6)
OPTION_NAMES = {
    "full_res": "satisfied at full processing resolution",
    "reduce_res": "reduced processing resolution",
    "shorten_baseline": "shortened baseline",
    "budget_synth": "full baseline within budget, views in between synthesized offline",
    "fixed": "fixed spacing (manual)",
    "fallback": "no disparity measured, even spacing within budget",
}


@dataclass
class Plan:
    option: str
    positions: list               # each position as "turns from the start", in capture order (from the far end back)
    step_turns: int
    pitch_mm: float
    proc_long: int
    kappa: float = float("nan")   # disparity change per mm of baseline (px/mm at proc_long resolution)
    delta_max_mm: float = float("nan")
    synth_per_gap: int = 0
    notes: list = field(default_factory=list)

    @property
    def n_views(self):
        return len(self.positions)

    @property
    def spacing_mm(self):
        return self.step_turns * self.pitch_mm

    def to_dict(self):
        d = dict(self.__dict__)
        d.update(n_views=self.n_views, spacing_mm=self.spacing_mm, option_name=OPTION_NAMES[self.option])
        return d


def grid_positions(top, bottom, step):
    # from turn top down to turn bottom, one position every step turns (both ends included), in capture order
    pos = list(range(top, bottom - 1, -step))
    if pos[-1] != bottom:
        pos.append(bottom)
    return pos


def plan_capture(d_lo, d_hi, baseline_mm, pitch_mm, total_turns, cfg):
    """d_lo / d_hi: smallest / largest ROI disparity at baseline baseline_mm and processing resolution proc_long.
    Neighbouring views may differ by at most max_px_step pixels of disparity (sampling condition of Chai et al. 2000):
        kappa = (d_hi - d_lo) / B, delta <= 1/kappa, rounded down to whole turns."""
    budget, max_px = int(cfg["budget"]), float(cfg["max_px_step"])
    base_long = int(cfg["proc_long"])
    kappa0 = max(d_hi - d_lo, 1e-6) / baseline_mm
    notes = [f"ROI disparity {d_lo:.1f}-{d_hi:.1f} px (baseline {baseline_mm:.1f} mm, long side {base_long} px)"
             f" → κ = {kappa0:.3f} px/mm"]
    plan = None

    # option 1: lower the processing resolution step by step (disparities shrink, allowed spacing grows)
    for f in cfg["res_factors"]:
        long_ = int(round(base_long * f))
        kappa = kappa0 * f
        dmax = max_px / kappa
        step = min(int(math.floor(dmax / pitch_mm + 1e-9)), total_turns)
        if step < 1:
            notes.append(f"long side {long_}: delta <= {dmax:.2f} mm, less than 1 turn x")
            continue
        pos = grid_positions(total_turns, 0, step)
        ok = len(pos) <= budget
        notes.append(f"long side {long_}: delta <= {dmax:.2f} mm -> every {step} turns ({step * pitch_mm:.2f} mm), "
                     f"{len(pos)} views {'ok' if ok else 'x over budget'}")
        if ok:
            plan = Plan("full_res" if f == cfg["res_factors"][0] else "reduce_res", pos, step, pitch_mm,
                        long_, kappa, dmax)
            break

    if plan is None:
        f = cfg["res_factors"][-1]
        long_, kappa = int(round(base_long * f)), kappa0 * f
        dmax = max_px / kappa
        step = max(1, int(math.floor(dmax / pitch_mm + 1e-9)))
        span = min((budget - 1) * step, total_turns)       # a budget larger than the travel must not leave the rail
        if span >= total_turns:
            # the budget covers the whole travel every `step` turns, but `step` turns still exceed delta_max
            # (step = 1 is already the densest in whole turns)
            pos = grid_positions(total_turns, 0, step)
            notes.append(f"every {step} turns over the whole travel ({len(pos)} views) is the densest in whole turns; "
                         f"the spacing {step * pitch_mm:.2f} mm "
                         f"is still {step * pitch_mm / dmax:.1f}x delta_max: slight ghosting in the blur")
            plan = Plan("reduce_res", pos, step, pitch_mm, long_, kappa, dmax)
        elif span * pitch_mm >= cfg["min_baseline_frac"] * baseline_mm:
            # option 2: shorten the baseline, centred on the travel
            top = total_turns - (total_turns - span) // 2
            pos = grid_positions(top, top - span, step)
            notes.append(f"baseline shortened to {span * pitch_mm:.1f} mm ({span} turns), every {step} turns, {len(pos)} views")
            plan = Plan("shorten_baseline", pos, step, pitch_mm, long_, kappa, dmax)
        else:
            # option 3: full baseline within budget, the missing views synthesized offline
            notes.append(f"shortening to {span * pitch_mm:.1f} mm would be below {cfg['min_baseline_frac'] * 100:.0f}% "
                         f"of the baseline; not shortened")
            step = int(math.ceil(total_turns / (budget - 1)))
            pos = grid_positions(total_turns, 0, step)
            synth = max(0, int(math.ceil(step * pitch_mm / dmax)) - 1)
            notes.append(f"{len(pos)} views within budget (every {step} turns, {step * pitch_mm:.2f} mm), "
                         f"{synth} views to synthesize between each pair")
            plan = Plan("budget_synth", pos, step, pitch_mm, long_, kappa, dmax, synth)

    # densify when there are too few views: refocusing needs enough views across the aperture for a good blur
    if plan.option in ("full_res", "reduce_res") and plan.n_views < cfg["min_views"]:
        n_old = plan.n_views
        step = max(1, total_turns // (int(cfg["min_views"]) - 1))
        plan.positions, plan.step_turns = grid_positions(total_turns, 0, step), step
        notes.append(f"the sampling condition needs only {n_old} views, but at least {cfg['min_views']} give a decent blur -> "
                     f"densified to every {step} turns, {plan.n_views} views")
    plan.notes = notes
    return plan


def plan_fixed(step, total_turns, pitch_mm, cfg, why="fixed spacing selected in the settings"):
    step = int(np.clip(step, 1, total_turns))
    p = Plan("fixed", grid_positions(total_turns, 0, step), step, pitch_mm, int(cfg["proc_long"]))
    p.notes = [f"{why}: every {step} turns ({step * pitch_mm:.2f} mm), {p.n_views} views"]
    return p


def plan_fallback(total_turns, pitch_mm, cfg, why):
    step = int(math.ceil(total_turns / (int(cfg["budget"]) - 1)))
    p = Plan("fallback", grid_positions(total_turns, 0, step), step, pitch_mm, int(cfg["proc_long"]))
    p.notes = [why, f"even spacing within budget: every {step} turns ({step * pitch_mm:.2f} mm), {p.n_views} views. "
                    f"For weak-texture scenes, switch on the projector and scout again"]
    return p


# ====================================================================== 5. Light-field stack: confidence / extra views / refocus
class LightFieldStack:
    """Rotate all views to one orientation (new x axis along the rail) and undistort - the online version of guide
    section 5, step 2.
    Afterwards views differ only by a shift along x: a point at 1/Z = delta/f moves by -delta*x_k pixels in view k
    relative to the virtual centre view (delta in px/mm, x_k = offset of view k in mm). Uniform delta = uniform 1/Z."""

    def __init__(self, images, s_mm, Rs, K, dist, R_ref, u_cam, long_side):
        h, w = images[0].shape[:2]
        sc = min(1.0, long_side / max(h, w))
        self.size = (int(round(w * sc)), int(round(h * sc)))
        Ks = scale_intrinsics(K, (w, h), self.size)
        sign = 1.0 if u_cam[0] >= 0 else -1.0
        x = sign * np.asarray(u_cam, np.float64) / np.linalg.norm(u_cam)
        z = np.array([0.0, 0.0, 1.0]) - x[2] * x
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        R_rect = np.vstack([x, y, z])   # reference camera -> rectified: x along the rail, z close to the optical axis
        self.views, self.weights, self.rots = [], [], []
        ones = np.ones((self.size[1], self.size[0]), np.float32)
        for img, Rk in zip(images, Rs):
            small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA) if img.shape[1] != self.size[0] else img
            M = R_rect @ R_ref @ Rk.T
            self.rots.append(M)          # camera k -> rectified (used by the export's chessboard depth check)
            mx, my = cv2.initUndistortRectifyMap(Ks, dist, M, Ks, self.size, cv2.CV_32FC1)
            self.views.append(cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
            self.weights.append(cv2.remap(ones, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
        s = np.asarray(s_mm, np.float64)
        self.s_ref = float(s.mean())
        self.x_mm = sign * (s - self.s_ref)
        self.K = Ks                     # the rectified views use these intrinsics too (no distortion)
        self.f = float(Ks[0, 0])
        self.center = int(np.argmin(np.abs(self.x_mm)))

    def refocus(self, delta):
        w, h = self.size
        acc = np.zeros((h, w, 3), np.float32)
        wsum = np.zeros((h, w), np.float32)
        for v, wt, xk in zip(self.views, self.weights, self.x_mm):
            M = np.float32([[1, 0, delta * xk], [0, 1, 0]])
            acc += cv2.warpAffine(v, M, (w, h)).astype(np.float32)
            wsum += cv2.warpAffine(wt, M, (w, h))
        return np.clip(acc / np.maximum(wsum, 1e-3)[..., None], 0, 255).astype(np.uint8)

    def consistency(self, roi, d_lo, d_hi, cfg):
        """Correspondence cue: for each delta align all views and compute the per-pixel variance across views; the
        delta with the smallest variance is the depth. Confidence conf = 1 - min variance / mean variance; ambiguity
        amb = lowest valley / second valley (closer to 1 = harder to tell apart).
        Textured pixels with low conf or high amb are "unreliable" - weak texture, occlusion and ghosting from too large
        view spacing all end up here."""
        n = int(cfg["n_depths"])
        w, h = self.size
        x0, y0, x1, y1 = roi_box(roi, (w, h)) if roi else (0, 0, w, h)
        pad = int(math.ceil(max(abs(d_lo), abs(d_hi)) * np.abs(self.x_mm).max())) + 2
        X0, X1 = max(0, x0 - pad), min(w, x1 + pad)
        cw, ch = X1 - X0, y1 - y0
        grays = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)[y0:y1, X0:X1].astype(np.float32) for v in self.views]
        wts = [wt[y0:y1, X0:X1] for wt in self.weights]
        deltas = np.linspace(d_lo, d_hi, n)
        cost = np.empty((n, ch, x1 - x0), np.float32)
        for i, d in enumerate(deltas):
            s1 = np.zeros((ch, cw), np.float32)
            s2 = np.zeros_like(s1)
            cnt = np.zeros_like(s1)
            for g, wt, xk in zip(grays, wts, self.x_mm):
                M = np.float32([[1, 0, d * xk], [0, 1, 0]])
                a = cv2.warpAffine(g, M, (cw, ch))
                wa = cv2.warpAffine(wt, M, (cw, ch))
                s1 += a * wa
                s2 += a * a * wa
                cnt += wa
            cnt = np.maximum(cnt, 1e-3)
            var = cv2.boxFilter(np.maximum(s2 / cnt - (s1 / cnt) ** 2, 0), -1, (5, 5))
            cost[i] = var[:, x0 - X0: x1 - X0]

        best = cost.argmin(0)
        cmin = cost.min(0)
        conf = 1 - cmin / (cost.mean(0) + 1e-6)
        far = np.abs(np.arange(n)[:, None, None] - best[None]) > 2
        c2 = np.where(far, cost, np.inf).min(0)
        amb = (cmin + 1e-3) / (c2 + 1e-3)
        ref = grays[self.center][:, x0 - X0: x1 - X0]
        textured = local_std(ref) >= cfg["weak_tex_std"]
        unreliable = textured & ((conf < cfg["conf_thr"]) | (amb > cfg["amb_thr"]))
        n_tex = int(textured.sum())
        frac = float(unreliable.sum() / max(n_tex, 1))
        d_best = deltas[best].astype(np.float32)

        # residual of each pair of neighbouring views: after aligning each pixel at its best delta, the mean difference
        # of the two views. Gaps with more ghosting score higher
        yy, xx = np.mgrid[0:ch, 0:x1 - x0].astype(np.float32)
        aligned = [cv2.remap(g, (xx + (x0 - X0) - d_best * xk).astype(np.float32), yy, cv2.INTER_LINEAR)
                   for g, xk in zip(grays, self.x_mm)]
        ev = unreliable if unreliable.sum() > 0.02 * max(n_tex, 1) else textured
        if ev.sum() == 0:
            ev = np.ones_like(textured)
        gap_scores = [float(np.abs(aligned[i] - aligned[i + 1])[ev].mean()) for i in range(len(aligned) - 1)]

        # full-size display images: ROI coloured, outside darkened
        base = (cv2.cvtColor(cv2.cvtColor(self.views[self.center], cv2.COLOR_BGR2GRAY),
                             cv2.COLOR_GRAY2BGR) * 0.35).astype(np.uint8)
        conf_vis = base.copy()
        cc = cv2.applyColorMap((np.clip(conf, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cc[unreliable] = (255, 0, 255)
        conf_vis[y0:y1, x0:x1] = cc
        depth = self.f / np.maximum(d_best, 1e-6)
        dn = ((d_best - d_lo) / max(d_hi - d_lo, 1e-6) * 255).clip(0, 255).astype(np.uint8)
        dc = cv2.applyColorMap(dn, cv2.COLORMAP_TURBO)
        dc[~textured | unreliable] = 0
        depth_vis = base.copy()
        depth_vis[y0:y1, x0:x1] = dc
        good = textured & ~unreliable
        z_med = float(np.median(depth[good])) if good.any() else float(self.f / ((d_lo + d_hi) / 2))
        return {"unreliable_frac": frac, "textured_frac": float(n_tex / textured.size),
                "conf_mean": float(conf[textured].mean()) if n_tex else 0.0,
                "gap_scores": gap_scores, "deltas": deltas, "z_median": z_med,
                "conf_vis": conf_vis, "depth_vis": depth_vis, "d_best": d_best, "good": good}


def decide_extras(cons, s_sorted, pitch, plan, cfg):
    """Extra-view decision: a view is added in the middle of every gap wider than the planner's sampling limit
    delta_max. Returns ([(midpoint mm, gap mm)], explanation).
    Unreliable pixels inside gaps that already satisfy the sampling condition come from weak texture, reflections or
    occlusion; more views do not fix that (run C, 11/04: four extra views at the rail ends added nothing), so they
    lead to advice instead of extra photos. Gaps under 1.5 turns are not split: the midpoint cannot be cranked
    accurately."""
    thr, max_extra = cfg["reshoot_unreliable_frac"], int(cfg["reshoot_max_extra"])
    dmax = plan.delta_max_mm if plan is not None and np.isfinite(plan.delta_max_mm) else float("inf")
    allow_alias = plan is None or plan.option not in ("budget_synth", "fallback")
    gaps = []
    for i in range(len(s_sorted) - 1):
        a, b = s_sorted[i], s_sorted[i + 1]
        gaps.append({"gap": b - a, "mid": (a + b) / 2, "score": cons["gap_scores"][i],
                     "feasible": b - a >= 1.5 * pitch, "alias": allow_alias and (b - a) > dmax * 1.05})
    frac = cons["unreliable_frac"]
    alias = [g for g in gaps if g["alias"]]
    if not alias:
        if frac <= thr:
            return [], (f"unreliable ROI pixels {frac * 100:.1f}% <= {thr * 100:.0f}%, no gap exceeds delta_max: "
                        f"no extra views needed")
        return [], (f"unreliable ROI pixels {frac * 100:.1f}% (threshold {thr * 100:.0f}%), but every gap is within the "
                    f"sampling limit: more views cannot add depth to weak texture, reflections or occlusions -> "
                    f"use the projector for such objects")
    cands = sorted((g for g in alias if g["feasible"]), key=lambda g: (-g["gap"], -g["score"]))
    chosen = sorted((g["mid"], g["gap"]) for g in cands[:max_extra])
    why = f"{len(alias)} gaps exceed delta_max = {dmax:.2f} mm (unreliable ROI pixels {frac * 100:.1f}%)"
    if not chosen:
        return [], why + ". But they are under 1.5 turns, the midpoints cannot be cranked accurately -> synthesize views offline"
    return chosen, why + f" -> extra views at {', '.join(f'{m:.1f}' for m, _ in chosen)} mm"


# ====================================================================== 6. Capture session state machine
STATE_NAMES = {"scout_start": "scout start", "scout_end": "scout end", "need_roi": "waiting for the ROI",
               "planning": "planning", "capture": "guided capture", "deciding": "choosing the next view",
               "reviewing": "checking for extra views", "capture_extra": "extra views", "done": "done"}
BUSY_WAIT = {"need_roi": "the ROI is drawn and the plan is ready", "planning": "planning is finished",
             "deciding": "the next view is chosen", "reviewing": "the extra-view check is finished"}
CSV_FIELDS = ["time", "id", "file", "raw", "state", "kind", "slot", "target_mm", "s_mm", "pos_err_mm", "tol_mm",
              "cmd_turns", "pitch", "scene_s_mm", "scene_diff_mm", "board_rot_deg", "cam_rot_deg", "off_axis_mm",
              "sharp_ratio", "bright_change", "overexp_roi", "reproj_px", "method", "decision", "reasons",
              "warnings", "analysis_s"]


def _num(v, nd=4):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def _rotvec(R):
    return cv2.Rodrigues(np.asarray(R, np.float64))[0].ravel()


class CaptureSession:
    """
    The capture state machine: scout start -> draw ROI -> scout end -> plan -> capture by plan -> extra-view check.
    Photos and targets match by time: the instruction is issued here, so the next photo belongs to the current target.

    Every photo's position is measured twice, independently:
      - background chessboard PnP: the most accurate position, but it measures "camera relative to the board"; if the
        board moves everything is off and PnP cannot tell
      - scene tracking (lf_scene): background only, orientation accurate to about 0.01 deg; checks the chessboard and
        tells "the camera turned" from "the board moved"
    Position = rail coordinate s solved from the chessboard corners with the orientation from the scene. When the two
    disagree the board moved: it is re-anchored from the scene position,
    and later PnP results are converted back to the board coordinates of the first photo (anchor frame), so the whole
    set stays in one coordinate system.

    Targets are not a fixed grid but "k whole turns from the last accepted position" (chained targets).
    The mm per turn starts from the scout baseline and is updated from the measured motion after every step
    (median, so one wrong crank does not matter).
    """

    def __init__(self, folder, cfg, intr):
        self.folder = folder
        self.cfg = dict(cfg)
        self.intr = intr
        self.log_dir = os.path.join(folder, LOG_DIRNAME)
        os.makedirs(self.log_dir, exist_ok=True)
        self.csv_path = os.path.join(self.log_dir, "capture_log.csv")
        self.json_path = os.path.join(self.log_dir, "session.json")
        self.pattern = (int(cfg["board_cols"]), int(cfg["board_rows"]))
        self.obj = board_object_points(*self.pattern, cfg["square_mm"]).astype(np.float64)
        self.T = int(cfg["scout_turns"])
        self.nominal_pitch = float(cfg["mm_per_turn"])
        self.pitch = self.nominal_pitch
        self.pitch_samples = []        # measured mm per turn of each step; the first is scout baseline / turns
        self._pitch_from = set()       # photos already sampled (a manual accept re-judges a photo; count it once)
        self.created = time.strftime("%Y-%m-%d %H:%M:%S")
        self.state = "scout_start"
        self.roi = None
        self.texture = None
        self.shots = []
        self.meas = {}
        self.targets = [self._target(0.0, "scout"), self._target(self.T * self.nominal_pitch, "scout")]
        self.order = [0, 1]
        self.R_ref = None              # current camera orientation (anchor frame); fixed-orientation solve without scene
        self.R_prev = None             # camera orientation of the last photo with a position
        self.R_cam0 = None             # camera orientation of the first scout photo: scene rotations are relative to it
        self.M = np.eye(3)             # current board coords -> anchor: X_anchor = M*X_current + c; identity if never moved
        self.c = np.zeros(3)
        self.R_of = {}                 # camera orientation of each photo in the anchor frame, for refocusing
        self._scene_obs = {}           # scene localization of each photo; refines scene depths once accepted
        self.tracker = None
        self.rail = None
        self.scout_poses = None
        self.board_moves = []
        self.cam_turns = []
        self.refs = {}
        self.plan = None
        self.chain = None
        self.scout = None
        self.review = None
        self.review_round = 0
        self.adaptive = False          # adaptive view selection for this set (decided when the plan arrives)
        self.adapt_hist = []           # one entry per adaptive decision (views, depth percentiles, limit, choice)
        self.adapt_gaps = []           # gaps over the sampling limit (a, b, beyond relax x delta_max) in mm, for the gauge
        self.adapt_left = None         # estimated views still needed
        self.adapt_stop = None         # why the adaptive capture stopped
        self.adapt_cons = None         # latest quick analysis (confidence / depth images for the GUI)
        self.pending = []
        self.overrides = {"accept": [], "void": []}
        self.events = []
        self.seq = 0
        self.instr = {}
        self.last_pos = None
        self._pitch_bad = False
        self._board_hint = None        # actual inner-corner count found in the last photo (when it differs)
        self._scout_tmp = None
        self._late_raw = {}            # CR3 arriving after the JPEG: file stem -> file name
        self._csv_backlog = []         # log rows kept while the file is locked
        self._csv_init()
        self._update_instruction()

    # ---------------------------------------------------------- helpers
    @staticmethod
    def _target(mm, kind, tol=None, head=None, gap_max=None, k=None, on=True):
        # head: previous accepted position on the chain; k: whole turns from head. Targets with k follow mm-per-turn updates
        # on: in projector mode, whether this position needs a projector-on photo
        return {"mm": float(mm), "kind": kind, "filled": {}, "tol": tol, "head": head, "gap_max": gap_max, "k": k,
                "on": on}

    def slots(self, ti=None):
        # in projector mode each position first gets a projector-off photo (chessboard, refocusing), then projector-on
        # (depth).
        # The projector-on photo may be taken only every proj_every positions: random dots have no period, so sparser
        # views still match correctly
        if not self.cfg["projector"]:
            return ["main"]
        if ti is not None and not self.targets[ti].get("on", True):
            return ["off"]
        return ["off", "on"]

    def _complete(self, ti):
        return all(s in self.targets[ti]["filled"] for s in self.slots(ti))

    def current(self):
        for ti in self.order:
            for s in self.slots(ti):
                if s not in self.targets[ti]["filled"]:
                    return ti, s
        return None, None

    def _event(self, level, text):
        self.events.append((time.strftime("%H:%M:%S"), level, text))

    def _dir_names(self):
        cw = self.cfg["scout_dir_name"]
        return cw, ("counterclockwise" if cw == "clockwise" else "clockwise")

    def _cam_word(self, positive):
        if self.rail is None:
            return "moves"
        return "moves right" if (self.rail.u_cam[0] >= 0) == positive else "moves left"

    def _shot_by_id(self, sid):
        for sh in self.shots:
            if sh["id"] == sid:
                return sh
        return None

    def _target_meas(self, ti, prefer):
        """The accepted photo of a position, the first available in `prefer` order."""
        filled = self.targets[ti]["filled"]
        for slot in prefer:
            if slot in filled:
                return self.meas.get(filled[slot]), self._shot_by_id(filled[slot])
        return None, None

    def _target_s(self, ti):
        _, sh = self._target_meas(ti, ("main", "off", "on"))
        return sh.get("s_mm") if sh is not None else None

    def _pose_meas(self, ti):
        # the photo of a position that has a chessboard pose (with the projector on the board may be disturbed)
        for slot in ("main", "off", "on"):
            sid = self.targets[ti]["filled"].get(slot)
            if sid is not None and self.meas.get(sid) is not None and self.meas[sid].board_ok:
                return self.meas[sid]
        return None

    def turns(self, mm):
        return mm / self.pitch

    def total_mm(self):
        return self.rail.baseline if self.rail else self.T * self.nominal_pitch

    # ---------------------------------------------------------- position measurement
    def _pose_anchor(self, m):
        # PnP pose in current board coordinates -> anchor frame: X_cam = R*X_current + t, X_current = M^T(X_anchor - c)
        R = m.R @ self.M.T
        return R, m.tvec - R @ self.c

    def _obj_anchor(self):
        return self.obj @ self.M.T + self.c

    def _scene(self, m):
        if self.tracker is None or m.scene_desc is None:
            return None
        sc = self.tracker.locate(m.scene_pts, m.scene_desc, int(self.cfg["scene_min_points"]))
        if sc is None or sc["rms_px"] > self.cfg["scene_max_rms_px"]:
            return None
        return sc

    def _reanchor(self, m, s, R_cam):
        """The chessboard moved: with the true camera orientation R_cam (from the scene) and position s known, solve where
        the new board lies in the anchor frame,
        and convert later PnP results back to the anchor frame. X_cam = m.R*X_current + m.t = R_cam*X_anchor + t_cam."""
        C = self.rail.C0 + s * self.rail.u
        t_cam = -R_cam @ C
        self.M = R_cam.T @ m.R
        self.c = R_cam.T @ (m.tvec - t_cam)
        # brightness is measured on the board; at a new board angle reflections change and earlier photos are no longer
        # comparable: the next accepted photo becomes the reference
        for ref in self.refs.values():
            ref["bright"] = None

    def _locate(self, m, shot, warns, checks):
        """Rail coordinate s. With scene points: orientation from the scene, position from the chessboard corners with
        that orientation; if the two disagree, re-anchor the chessboard.
        Without enough scene points: chessboard only (an orientation change > rot_trust_deg counts as real and free PnP
        is used)."""
        cfg, trust = self.cfg, self.cfg["rot_trust_deg"]
        R_a, t_a = self._pose_anchor(m)
        obj = self._obj_anchor()
        sc = self._scene(m)
        if sc is not None:
            R_cam = cv2.Rodrigues(sc["omega"])[0] @ self.R_cam0
            board_rot = rot_angle_deg(R_a, R_cam)
            s = rail_position_1d(m.corners, obj, m.K, m.dist, R_cam, self.rail)
            C = camera_center(R_cam, translation_fixed_R(m.corners, obj, m.K, m.dist, R_cam))
            off = self.rail.position(C)[1]
            s_board, diff = s, s - sc["s"]
            tol = max(cfg["cons_tol_mm"], 4 * sc["s_std"])
            shot.update(scene_s_mm=_num(sc["s"]), scene_diff_mm=_num(diff, 3), board_rot_deg=_num(board_rot, 3),
                        omega=[float(v) for v in sc["omega"]])
            method = "chessboard + scene"
            moved = board_rot > cfg["board_rot_tol_deg"] or abs(diff) > tol
            if moved:
                # the scene says the camera is here, facing this way, the chessboard disagrees: the board moved.
                # Re-anchor the board from the scene and use the scene position for this photo
                self._reanchor(m, sc["s"], R_cam)
                s, off, method = sc["s"], 0.0, "scene (chessboard moved)"
                shot["reanchored"] = True
                self.board_moves.append({"shot": shot["id"], "file": shot["file"], "deg": board_rot, "diff_mm": diff})
                msg = (f"Background chessboard moved (turned about {board_rot:.2f} deg, position off {diff:+.2f} mm); "
                       f"re-anchored from the scene. "
                       f"Please fix the board firmly")
                warns.append(msg)
                self._event("warn", f"{m.name}: {msg}")
            checks.append({"name": "Scene check", "value": f"chessboard {s_board:.2f} / scene {sc['s']:.2f} mm"
                                                         f" ({sc['n']} points, board turned {board_rot:.2f} deg)",
                           "thr": f"±{tol:.2f} mm / ≤ {cfg['board_rot_tol_deg']}°", "res": "warn" if moved else "ok"})
            R_use = R_cam
            cam_rot = rot_angle_deg(R_cam, self.R_prev) if self.R_prev is not None else 0.0
            if cam_rot > trust:
                # the scene measures the rotation accurately and position and refocusing compensate it; small rotations
                # are only logged, large ones prompt a clamp check
                self.cam_turns.append({"shot": shot["id"], "deg": cam_rot})
                if cam_rot > cfg["rot_warn_deg"]:
                    warns.append(f"Camera turned {cam_rot:.2f} deg (compensated; if this happens often, check the clamp "
                                 f"and the rail base)")
        else:
            cam_rot = rot_angle_deg(R_a, self.R_prev) if self.R_prev is not None else 0.0
            if cam_rot > trust:
                C = camera_center(R_a, t_a)
                s, off = self.rail.position(C)
                R_use, method = R_a, "free PnP"
                warns.append(f"Camera or background chessboard turned {cam_rot:.2f} deg (too few background points to "
                             f"tell which); free PnP used for this photo")
            else:
                C = camera_center(self.R_ref, translation_fixed_R(m.corners, obj, m.K, m.dist, self.R_ref))
                off = self.rail.position(C)[1]
                s = rail_position_1d(m.corners, obj, m.K, m.dist, self.R_ref, self.rail)
                R_use, method = self.R_ref, "fixed orientation"
        lim = cfg["rot_warn_deg"] if sc is not None else trust
        checks.append({"name": "Camera rotation", "value": f"{cam_rot:.3f} deg" + (" (scene)" if sc is not None else " (chessboard)"),
                       "thr": f"≤ {lim}°", "res": "warn" if cam_rot > lim else "ok"})
        self.R_ref = R_use
        self.R_prev = R_use
        self.R_of[shot["id"]] = R_use
        self._scene_obs[shot["id"]] = sc
        self.last_pos = s
        shot.update(s_mm=_num(s), off_axis_mm=_num(off, 3), method=method, cam_rot_deg=_num(cam_rot, 3))

    # ---------------------------------------------------------- a photo arrives
    def handle(self, m):
        if self.state in BUSY_WAIT:
            self.pending.append(m)
            self._event("info", f"{m.name} received; judged once {BUSY_WAIT[self.state]}")
            return []
        stem = os.path.splitext(m.name)[0].lower()
        shot = {"id": len(self.shots) + 1, "time": time.strftime("%H:%M:%S"), "file": m.name, "path": m.path,
                "raw": os.path.basename(m.raw_path) if m.raw_path else self._late_raw.get(stem, ""),
                "state": self.state, "t": time.time(), "analysis_s": _num(m.t_analysis, 3),
                "reproj_px": _num(m.reproj_px, 3),
                # the instruction shown when this photo was taken: start position and commanded turns. Compared with the
                # measured motion it gives the mm per turn
                "cmd_turns": self.instr.get("move_turns"), "from_mm": self.instr.get("current_mm")}
        self.shots.append(shot)
        self.meas[shot["id"]] = m
        ti, slot = self.current()
        if ti is None:
            return self._handle_unplanned(shot, m)
        tgt = self.targets[ti]
        shot.update(target=ti, slot=slot, kind=tgt["kind"], target_mm=_num(tgt["mm"]))
        reasons, warns, checks = [], [], []
        # a scout photo without chessboard cannot define the rail coordinate, so it cannot be force-accepted
        forced = m.name in self.overrides["accept"] and (m.board_ok or tgt["kind"] != "scout")
        self._pitch_bad = False
        self._board_hint = None

        if not m.ok:
            reasons.append(m.msg or "Cannot read the photo")
            checks.append({"name": "Read", "value": m.msg, "thr": "", "res": "bad"})
        else:
            self._check_board(m, shot, slot, tgt, reasons, warns, checks)
            self._check_same_spot(shot, slot, tgt, reasons, checks)
            if self.state == "scout_end" and self.rail is None and not reasons and ti == 1:
                self._check_scout_end(m, shot, reasons, warns, checks)
            elif self.rail is not None and shot.get("s_mm") is not None and tgt["kind"] != "scout":
                self._learn_pitch(shot)
                if tgt.get("k") and tgt.get("head") is not None and slot != "on":
                    # the target means "k turns from the last photo": once the mm per turn is learned the target moves
                    # with it,
                    # so an error in the mm-per-turn estimate is not blamed on the operator
                    tgt["mm"] = tgt["head"] - tgt["k"] * self.pitch
                self._check_position(shot, tgt, reasons, checks)
            self._check_quality(m, shot, slot, reasons, warns, checks)
        if forced and reasons:
            warns.append("Accepted manually (reason: " + "; ".join(reasons) + ")")
            reasons = []
        shot.update(checks=checks, reasons=reasons, warnings=warns, pitch=_num(self.pitch))
        if reasons:
            shot["decision"] = "reject"
            self._scene_obs.pop(shot["id"], None)
            self._event("bad", f"x {m.name} needs a retake: " + "; ".join(reasons))
            self._csv_write(shot)
            self._update_instruction(reject=reasons, warns=warns)
            self.save()
            return ["beep_bad"]
        return self._accept(shot, m, ti, slot, warns)

    def _check_board(self, m, shot, slot, tgt, reasons, warns, checks):
        if m.board_ok:
            checks.append({"name": "Background chessboard", "value": f"detected (reprojection {m.reproj_px:.2f} px)",
                           "thr": "", "res": "ok"})
            if self.rail is not None:
                self._locate(m, shot, warns, checks)
        elif slot == "on" and "off" in tgt["filled"]:
            # projected dots on the chessboard can break detection; the camera did not move, so take the position of
            # the projector-off photo at the same place.
            # with scene tracking, confirm from the background that it really did not move (dots on the objects do not
            # affect the background)
            prev = self._shot_by_id(tgt["filled"]["off"])
            sc = self._scene(m) if self.rail is not None else None
            shot.update(s_mm=sc["s"] if sc is not None else prev.get("s_mm"),
                        method="scene (projector on)" if sc is not None else "projector-off photo at the same position")
            self.R_of[shot["id"]] = (cv2.Rodrigues(sc["omega"])[0] @ self.R_cam0 if sc is not None
                                     else self.R_of.get(prev["id"], self.R_ref))
            warns.append("Chessboard not detected with the projector on; position " + ("from the background" if sc is not None else "taken from the projector-off photo"))
            checks.append({"name": "Background chessboard", "value": "not detected (projector)", "thr": "", "res": "warn"})
        elif m.board_hint is not None and self.R_ref is None:
            # nothing has worked in this set yet and another size is found: almost certainly a wrong setting, not exposure
            # or focus.
            # not judged this way mid-capture (R_ref known): a partly covered board can accidentally fit a smaller size
            cols, rows = m.board_hint
            self._board_hint = m.board_hint
            reasons.append(f"The photo shows a {cols}x{rows} inner-corner chessboard, the settings say "
                           f"{self.pattern[0]}x{self.pattern[1]} - not an exposure problem")
            checks.append({"name": "Background chessboard", "value": f"actual {cols}x{rows}, setting {self.pattern[0]}x{self.pattern[1]}",
                           "thr": "", "res": "bad"})
        else:
            reasons.append("Background chessboard not detected (covered / out of frame / too blurred)")
            checks.append({"name": "Background chessboard", "value": "not detected", "thr": "", "res": "bad"})

    def _check_same_spot(self, shot, slot, tgt, reasons, checks):
        """The projector-on photo must be taken at the same place as the projector-off photo: the camera must not move
        in between.
        The scout ends have no position check, so this is the only place that catches "touched the crank before the
        projector-on photo"."""
        if slot != "on" or "off" not in tgt["filled"]:
            return
        self._check_projected(shot, tgt)
        s_off = self._shot_by_id(tgt["filled"]["off"]).get("s_mm")
        if s_off is None or shot.get("s_mm") is None:
            return
        d = shot["s_mm"] - s_off
        lim = max(self.cfg["pos_tol_mm"], 0.25 * self.pitch)
        ok = abs(d) <= lim
        checks.append({"name": "Same place as projector-off", "value": f"off by {d:+.2f} mm", "thr": f"+/-{lim:.2f} mm",
                       "res": "ok" if ok else "bad"})
        if not ok:
            reasons.append(f"This projector-on photo is {d:+.2f} mm (about {d / self.pitch:+.1f} turns) from the "
                           f"projector-off one: the camera moved in between")
            # crank back to the projector-off photo and shoot again (the target is its measured position)
            tgt["mm"] = s_off

    def _check_projected(self, shot, tgt):
        """The ROI of the projector-on photo should be brighter than the projector-off one: equal brightness means the
        projector is off, mis-aimed, or the projection area misses the objects.
        Only a warning, not a rejection (a weak projector can be fine), but finding out after the whole set would waste
        it, so every photo is checked."""
        m_on, m_off = self.meas.get(shot["id"]), self.meas.get(tgt["filled"]["off"])
        if self.roi is None or m_on is None or m_off is None or m_on.preview is None or m_off.preview is None:
            return
        x0, y0, x1, y1 = roi_box(self.roi, (m_on.preview.shape[1], m_on.preview.shape[0]))
        g_on = float(cv2.cvtColor(m_on.preview[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean())
        g_off = float(cv2.cvtColor(m_off.preview[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean())
        shot["proj_gain"] = _num(g_on / max(g_off, 1e-6), 3)
        if g_on < 1.03 * g_off:
            shot.setdefault("_warn", []).append(
                f"The projector-on photo's ROI is only {(g_on / max(g_off, 1e-6) - 1) * 100:+.0f}% brighter: is the projector "
                f"off, mis-aimed, "
                f"or does the projection area miss the objects?")

    def _check_scout_end(self, m, shot, reasons, warns, checks):
        m0 = self._pose_meas(0)
        if m0 is None or self.R_ref is None:
            reasons.append("The start photo has no chessboard pose, so the rail coordinate cannot be set up -> click "
                           "\"Restart this set\"")
            return
        rot = rot_angle_deg(m0.R, m.R)
        trust = self.cfg["rot_trust_deg"]
        if rot > trust:
            # PnP orientation noise is about 0.02 deg on real photos; 0.1 deg or more is a real turn (11/03 run: 0.41 deg
            # during the 32-turn scout).
            # assuming "orientation unchanged" then makes the baseline 13% short and every "crank N turns" after it wrong
            R0, t0, R1, t1, R_ref = m0.R, m0.tvec, m.R, m.tvec, m.R
            how = "each end with its own orientation"
            warns.append(f"Camera turned {rot:.2f} deg during the scout (the rail or clamp twisted on the long crank); "
                         f"baseline computed with each end's own orientation")
        else:
            R_ref = average_rotation([m0.R, m.R])
            R0 = R1 = R_ref
            t0 = translation_fixed_R(m0.corners, self.obj, m0.K, m0.dist, R_ref)
            t1 = translation_fixed_R(m.corners, self.obj, m.K, m.dist, R_ref)
            how = "fixed orientation"
        C0, C1 = camera_center(R0, t0), camera_center(R1, t1)
        B = float(np.linalg.norm(C1 - C0))
        pitch = B / self.T
        dev = pitch / self.nominal_pitch - 1
        shot.update(s_mm=_num(B), method=how, cam_rot_deg=_num(rot, 3))
        self.last_pos = B
        tol = self.cfg["scout_pitch_tol"]
        res = "ok" if abs(dev) <= tol else "bad"
        checks.append({"name": "Camera rotation", "value": f"{rot:.3f} deg", "thr": f"<= {trust} deg",
                       "res": "warn" if rot > trust else "ok"})
        checks.append({"name": "Scout baseline", "value": f"{B:.2f} mm -> {pitch:.4f} mm/turn ({dev * 100:+.1f}%)",
                       "thr": f"nominal {self.nominal_pitch} +/-{tol * 100:.0f}%", "res": res})
        if res == "bad":
            self._pitch_bad = True
            reasons.append(f"Measured baseline {B:.1f} mm, i.e. {pitch:.3f} mm per turn, {dev * 100:+.0f}% from nominal: "
                           f"check that you cranked {self.T} turns; if the rail really is not {self.nominal_pitch} mm per turn, click \"Accept this photo anyway\"")
        self._scout_tmp = {"R0": R0, "t0": t0, "R1": R1, "t1": t1, "R_ref": R_ref, "C0": C0, "C1": C1,
                           "omega": _rotvec(R1 @ R0.T)}

    def _learn_pitch(self, shot):
        """Measured motion of each step / commanded turns = mm per turn of that step. The median of all samples is used,
        so one wrong crank does not bias it."""
        q, s0, s = shot.get("cmd_turns"), shot.get("from_mm"), shot.get("s_mm")
        if (not self.cfg["learn_pitch"] or not q or s0 is None or s is None or abs(q) < 1
                or shot["file"] in self._pitch_from):
            return
        # more than half a turn from the expectation = miscounted turns (one too many or too few), not a wrong pitch;
        # do not learn from it
        if abs(s - s0 - q * self.pitch) > 0.4 * self.pitch:
            return
        r = (s - s0) / q
        self._pitch_from.add(shot["file"])
        self.pitch_samples.append(r)
        new = float(np.median(self.pitch_samples))
        if abs(new / self.pitch - 1) > 0.01:
            self._event("info", f"mm per turn updated from measurements: {self.pitch:.3f} -> {new:.3f} mm ({len(self.pitch_samples)} samples)")
        self.pitch = new

    def _tol_for(self, step_mm):
        """Position tolerance = max(pos_tol_mm, 25% of the spacing), but at most half a turn, so one turn too many or
        too few is always caught."""
        c = self.cfg
        return float(min(max(c["pos_tol_mm"], c["pos_tol_frac"] * step_mm), c["pos_tol_max_turns"] * self.pitch))

    def _check_position(self, shot, tgt, reasons, checks):
        target = tgt["mm"]
        tol = tgt["tol"] if tgt["tol"] is not None else self._tol_for(self.pitch)
        err = shot["s_mm"] - target
        shot.update(target_mm=_num(target), pos_err_mm=_num(err), tol_mm=_num(tol, 3))
        ok = abs(err) <= tol
        checks.append({"name": "Rail position", "value": f"{shot['s_mm']:.2f} mm (target {target:.2f}, error {err:+.2f})",
                       "thr": f"±{tol:.2f} mm", "res": "ok" if ok else "bad"})
        if not ok:
            reasons.append(f"Position off by {err:+.2f} mm (about {err / self.pitch:+.2f} turns)")
        if tgt.get("gap_max") and tgt.get("head") is not None:
            gap = abs(tgt["head"] - shot["s_mm"])
            if gap > tgt["gap_max"]:
                reasons.append(f"{gap:.2f} mm from the previous photo, more than the sampling limit {tgt['gap_max']:.2f} mm (refocusing would ghost)")
        off = shot.get("off_axis_mm")
        if off is not None:
            r = "warn" if off > self.cfg["off_axis_warn_mm"] else "ok"
            checks.append({"name": "Off the rail line", "value": f"{off:.2f} mm", "thr": f"<= {self.cfg['off_axis_warn_mm']} mm",
                           "res": r})
            if r == "warn":
                shot.setdefault("_warn", []).append(f"{off:.2f} mm off the rail line")

    def _check_quality(self, m, shot, slot, reasons, warns, checks):
        ref = self.refs.get(slot)
        if ref is None:
            checks.append({"name": "Sharpness / brightness", "value": "this is the reference photo", "thr": "", "res": "na"})
        elif m.sharp_where != ref["where"]:
            checks.append({"name": "Sharpness / brightness", "value": "no chessboard, cannot compare with the reference", "thr": "", "res": "na"})
        else:
            ratio = m.sharp / max(ref["sharp"], 1e-6)
            ok = ratio >= self.cfg["sharp_min_ratio"]
            shot["sharp_ratio"] = _num(ratio)
            checks.append({"name": f"Sharpness ({m.sharp_where})", "value": f"{ratio * 100:.0f}%",
                           "thr": f"≥ {self.cfg['sharp_min_ratio'] * 100:.0f}%", "res": "ok" if ok else "bad"})
            if not ok:
                reasons.append(f"Sharpness only {ratio * 100:.0f}% of the first photo -> probably shake: let go of the crank and wait 2 s before shooting")
            if ref["bright"] is None:
                checks.append({"name": "Brightness", "value": "chessboard just moved, this photo is the new reference", "thr": "", "res": "na"})
            else:
                chg = m.bright / max(ref["bright"], 1e-6) - 1
                ok = abs(chg) <= self.cfg["bright_tol"]
                shot["bright_change"] = _num(chg)
                checks.append({"name": f"Brightness ({m.bright_where})", "value": f"{chg * 100:+.1f}%",
                               "thr": f"±{self.cfg['bright_tol'] * 100:.0f}%", "res": "ok" if ok else "bad"})
                if not ok:
                    reasons.append(f"Brightness changed {chg * 100:+.1f}% -> lighting changed (desk lamp / window / flickering lights)")
        if self.roi is not None and m.preview is not None:
            q = roi_quality(m.preview, self.roi, self.cfg)
            shot["overexp_roi"] = _num(q["overexp"])
            r = "warn" if q["overexp"] > self.cfg["overexp_frac"] else "ok"
            checks.append({"name": "ROI over-exposure", "value": f"{q['overexp'] * 100:.2f}%",
                           "thr": f"≤ {self.cfg['overexp_frac'] * 100:.0f}%", "res": r})
            if r == "warn":
                warns.append(f"{q['overexp'] * 100:.1f}% of the ROI is over-exposed (better to lower the exposure and shoot the set again)")
        warns.extend(shot.pop("_warn", []))

    def _accept(self, shot, m, ti, slot, warns):
        shot["decision"] = "accept"
        self.targets[ti]["filled"][slot] = shot["id"]
        if slot not in self.refs and m.ok:
            self.refs[slot] = {"sharp": m.sharp, "bright": m.bright, "where": m.sharp_where, "shot": shot["id"]}
        elif slot in self.refs and m.ok and m.bright_where == self.refs[slot]["where"]:
            # brightness vs the previous accepted photo: as the board moves slowly in the frame, vignetting and viewing
            # angle make it drift slowly (3.5% over a whole run),
            # which is not a lighting change; what must be caught is a sudden change like a light switched on or off
            self.refs[slot]["bright"] = m.bright
        if ti == 0 and self.R_ref is None and m.board_ok:
            self.R_ref = m.R.copy()
            self.R_prev = self.R_ref
            self.R_of[shot["id"]] = self.R_ref
            shot["s_mm"] = 0.0
            if self.roi is not None:
                self._update_texture()
        if ti == 1 and self.rail is None and m.board_ok and self._scout_tmp is not None:
            self._build_rail(shot)
        sc = self._scene_obs.pop(shot["id"], None)
        if sc is not None and self.tracker is not None and shot.get("s_mm") is not None:
            self.tracker.add(sc["idx"], sc["disp"], shot["s_mm"], sc["omega"])
        tail = f" (note: {'; '.join(warns)})" if warns else ""
        self._event("warn" if warns else "ok", f"OK {m.name}{tail}")
        self._csv_write(shot)
        actions = ["beep_ok"]
        if m.name in self.overrides["void"]:
            self._void_shot(shot, quiet=True)
        actions += self._advance(warns)
        self.save()
        return actions

    def _build_rail(self, shot):
        tmp = self._scout_tmp
        m0, m1 = self._pose_meas(0), self.meas[shot["id"]]
        self.R_ref = tmp["R_ref"]
        self.rail = RailFrame(self.R_ref, tmp["C0"], tmp["C1"], self.T)
        self.pitch = self.rail.pitch
        self.pitch_samples = [self.pitch]
        self.scout_poses = (tmp["R0"], tmp["t0"], tmp["R1"], tmp["t1"])
        self.R_cam0 = tmp["R0"]
        self.R_prev = tmp["R1"]
        # the start photos are at s = 0 by definition (including a projector photo without chessboard)
        for sid in self.targets[0]["filled"].values():
            self._shot_by_id(sid)["s_mm"] = 0.0
            self.R_of[sid] = tmp["R0"]
        self.R_of[shot["id"]] = tmp["R1"]
        shot["s_mm"] = _num(self.rail.baseline)
        self.targets[1]["mm"] = self.rail.baseline
        self.last_pos = self.rail.baseline
        side = "right" if self.rail.u_cam[0] >= 0 else "left"
        self._event("info", f"Rail coordinate set up: baseline {self.rail.baseline:.2f} mm, {self.pitch:.4f} mm per turn; "
                            f"cranking {self._dir_names()[0]} moves the camera {side}")
        # scene tracking: anchored at the first scout photo, 1/Z of every background point calibrated with the scout
        # baseline
        self.tracker = None
        if self.cfg["scene_check"] and m0.scene_desc is not None and m1.scene_desc is not None:
            tr = SceneTracker(m0.scene_pts, m0.scene_desc, m0.preview_K, self.R_cam0 @ self.rail.u)
            tr.add_view(m1.scene_pts, m1.scene_desc, self.rail.baseline, tmp["omega"])
            n = tr.ready_points()
            if n >= self.cfg["scene_min_points"]:
                self.tracker = tr
                self._event("info", f"Scene tracking ready: {n} background points; every photo will be checked against it")
            else:
                self._event("warn", f"Only {n} usable background points: positions cannot be checked independently, so a "
                                    f"moved chessboard would go unnoticed. Fix the board firmly")

    # ---------------------------------------------------------- chained targets
    def _chain_step(self):
        """Turns for this step. Auto planning converts the planned spacing and delta_max to whole turns and recomputes
        when the mm per turn is updated."""
        p = self.plan
        if p.option in ("fixed", "budget_synth", "fallback"):
            k = p.step_turns
        else:
            k = max(1, int(round(p.spacing_mm / self.pitch)))
            if np.isfinite(p.delta_max_mm):
                k = max(1, min(k, int(math.floor(p.delta_max_mm / self.pitch + 1e-9))))
        return k, k * self.pitch

    def _gap_limit(self):
        p = self.plan
        if p is not None and p.option in ("full_res", "reduce_res", "shorten_baseline") and np.isfinite(p.delta_max_mm):
            return p.delta_max_mm * 1.1
        return None

    def _chain_head(self):
        """The last accepted position on the chain (mm)."""
        for ti in reversed(self.order):
            if self.targets[ti]["kind"] == "plan" and self._complete(ti):
                s = self._target_s(ti)
                return s if s is not None else self.targets[ti]["mm"]
        if self.chain and self.chain["from_scout"]:
            return self.rail.baseline
        return None

    def _plan_next(self, head):
        """One more step from head towards the end; returns (target mm, spacing of this step, whole turns), or None
        when done.
        Every step is whole turns: the operator only counts turns and never estimates "three quarters of a turn"."""
        k, step = self._chain_step()
        end, p = self.chain["end"], self.pitch
        if head is None:                    # with a shortened baseline the first target is the chain start
            return self.chain["start"], step, None
        rem = head - end
        lim = self._gap_limit()
        # when one turn already exceeds delta_max (the densest the budget allows), one step from the end is the end;
        # otherwise an extra photo lands next to it
        done_gap = max(min(1.25 * step, lim), 1.05 * step) if lim else 1.25 * step
        if rem <= done_gap:
            # when the end is the scout start photo (s = 0), it closes the last gap; otherwise go on in whole turns
            if self.chain["end_is_scout"] or rem < 0.5 * p:
                return None
            n = max(1, int(round(rem / p)))
            return head - n * p, n * p, n
        if rem < 2 * step:                  # split the last stretch roughly in two, in whole turns, to avoid a tiny gap
            n = max(1, int(round(rem / 2 / p)))
            return head - n * p, n * p, n
        return head - step, step, k

    def _extend_chain(self):
        head = self._chain_head()
        nxt = self._plan_next(head)
        if nxt is None:
            return False
        mm, step, k = nxt
        tol = self._tol_for(step)
        lim = self._gap_limit()
        # the gap limit must not be smaller than the planned step (when one turn exceeds delta_max), or every photo
        # would be "too far"
        gap_max = max(lim, step + 0.5 * tol) if lim else None
        n_plan = sum(1 for i in self.order if self.targets[i]["kind"] == "plan")
        on = (n_plan + 1) % max(1, int(self.cfg["proj_every"])) == 0
        self.targets.append(self._target(mm, "plan", tol=tol, head=head, gap_max=gap_max, k=k, on=on))
        self.order.append(len(self.targets) - 1)
        return True

    def future_targets(self):
        """Positions still to be taken after the current target (assuming every photo lands on target), for the GUI."""
        ti, _ = self.current()
        if ti is None:
            return []
        if self.state == "capture_extra":
            return [self.targets[i]["mm"] for i in self.order if not self._complete(i) and i != ti]
        if self.state != "capture" or self.chain is None or self.adaptive:
            return []          # adaptive: the later positions are not known yet, they depend on the next photos
        out, h = [], self.targets[ti]["mm"]
        for _ in range(200):
            nxt = self._plan_next(h)
            if nxt is None:
                break
            out.append(nxt[0])
            h = nxt[0]
        return out

    def _advance(self, warns=None):
        # the flow is linear and the operator faces one thing at a time: start -> ROI -> end -> plan -> capture
        actions = []
        if self.state == "scout_start" and self._complete(0):
            self.state = "scout_end" if self.roi is not None else "need_roi"
        if self.state == "scout_end" and self._complete(1):
            self.state = "planning"
            actions.append("need_plan")
        if self.state == "capture" and self.current()[0] is None:
            if self.adaptive:
                # the next position depends on what the views so far show: analyse them first (background job)
                self.state = "deciding"
                actions.append("need_decide")
            elif not self._extend_chain():
                self.state = "reviewing"
                actions.append("need_review")
        if self.state == "capture_extra" and self.current()[0] is None:
            self.state = "reviewing"
            actions.append("need_review")
        self._update_instruction(accepted=True, warns=warns)
        return actions

    def _handle_unplanned(self, shot, m):
        shot.update(decision="unplanned", kind="unplanned", reasons=[], warnings=[], checks=[])
        if m.ok and m.board_ok and self.rail is not None:
            self._locate(m, shot, [], [])
            self._scene_obs.pop(shot["id"], None)
            self._event("info", f"{m.name}: unplanned photo at {shot['s_mm']:.2f} mm")
        else:
            self._event("info", f"{m.name}: unplanned photo")
        self._csv_write(shot)
        self.save()
        return []

    # ---------------------------------------------------------- ROI / texture
    def set_roi(self, roi):
        self.roi = tuple(float(v) for v in roi)
        note = self._update_texture()
        self._event("info", "ROI set" + (f": weak texture {self.texture['weak_ratio'] * 100:.0f}%" if self.texture else ""))
        if self.state == "need_roi":
            self.state = "scout_end"
        self._update_instruction(note=note)
        actions = []
        pend, self.pending = self.pending, []
        for m in pend:
            actions += self.handle(m)
        self.save()
        return actions

    def _update_texture(self):
        m, _ = self._target_meas(0, ("main", "off", "on"))
        if m is None or m.preview is None or self.roi is None:
            return None
        self.texture = roi_quality(m.preview, self.roi, self.cfg)
        if self.texture["weak_ratio"] > self.cfg["weak_tex_ratio"] and not self.cfg["projector"]:
            note = f"ROI has {self.texture['weak_ratio'] * 100:.0f}% weak texture; consider the projector (Details -> Settings)"
            self._event("warn", note)
            return note
        return None

    # ---------------------------------------------------------- planning (slow; the GUI runs it in the background)
    def planning_job(self):
        prefer = ("on", "main", "off")
        imgA, _ = self._target_meas(0, prefer)
        imgB, _ = self._target_meas(1, prefer)
        R0, t0, R1, t1 = self.scout_poses
        R_rel = R1 @ R0.T                      # relative pose of the scout ends: X1 = R_rel*X0 + T_rel
        T_rel = t1 - R_rel @ t0
        K, dist = imgA.preview_K, imgA.dist
        roi, cfg = self.roi, dict(self.cfg)
        B, pitch, T = self.rail.baseline, self.pitch, self.T

        def job():
            sc = scout_disparity(imgA.preview, imgB.preview, K, dist, R_rel, T_rel, roi, cfg)
            if cfg["plan_mode"] == "fixed":
                plan = plan_fixed(int(cfg["fixed_step_turns"]), T, pitch, cfg)
                if sc["reliable"]:
                    # fixed spacing does not use delta_max for the plan, but the extra-view check and the report compare
                    # the real spacing with it
                    plan.kappa = max(sc["d_hi"] - sc["d_lo"], 1e-6) / B
                    plan.delta_max_mm = cfg["max_px_step"] / plan.kappa
                    plan.notes.append(f"the sampling condition asks for delta <= {plan.delta_max_mm:.2f} mm (long side {cfg['proc_long']})")
            elif sc["reliable"]:
                plan = plan_capture(sc["d_lo"], sc["d_hi"], B, pitch, T, cfg)
            else:
                plan = plan_fallback(T, pitch, cfg, sc["msg"])
            return {"scout": sc, "plan": plan}
        return job

    def apply_planning(self, res):
        if self.state != "planning":
            return []
        self.scout, self.plan = res["scout"], res["plan"]
        p, B = self.plan, self.rail.baseline
        step = p.step_turns * self.pitch
        start, end = B * p.positions[0] / self.T, B * p.positions[-1] / self.T
        self.chain = {"start": start, "end": 0.0 if end < 0.5 * step else end,
                      "from_scout": abs(start - B) < 0.5 * step, "end_is_scout": end < 0.5 * step}
        # when re-planning, untaken targets of the old plan are dropped
        self.order = [i for i in self.order if self.targets[i]["kind"] != "plan" or self._complete(i)]
        self.state = "capture"
        sc = self.scout
        if sc.get("reliable"):
            self._event("info", f"Scout: ROI depth about {sc['z_near']:.0f}-{sc['z_far']:.0f} mm, "
                                f"{sc['valid_frac'] * 100:.0f}% matched")
        elif sc.get("msg"):
            self._event("warn", "Scout: " + sc["msg"])
        self.adaptive = (self.cfg["plan_mode"] == "adaptive" and p.option in ("full_res", "reduce_res")
                         and np.isfinite(p.delta_max_mm))
        self.adapt_hist, self.adapt_gaps, self.adapt_stop, self.adapt_left = [], [], None, None
        if self.adaptive:
            self._event("info", f"Plan: sampling limit delta_max = {p.delta_max_mm:.2f} mm (long side {p.proc_long} px); "
                                f"an even grid would need about {p.n_views} views. Adaptive selection: every next "
                                f"position is chosen from the views taken so far, and the set stops once the "
                                f"analysis says it is enough")
        else:
            self._event("info", f"Plan: {OPTION_NAMES[p.option]} -> about {p.n_views} views, every {p.step_turns} turns"
                                f" ({step:.2f} mm), offline processing long side {p.proc_long} px")
        note = None
        if sc.get("bg_frac", 0) > 0.03:
            self._event("info", f"{sc['bg_frac'] * 100:.0f}% of the ROI pixels are far background; left out of planning")
        if np.isfinite(p.delta_max_mm) and step > 1.05 * p.delta_max_mm:
            note = (f"Spacing {step:.2f} mm is {step / p.delta_max_mm:.1f}x the sampling limit {p.delta_max_mm:.2f} mm; "
                    f"the blur will ghost. Tighten the ROI, move the objects a bit farther, or raise the view budget")
            self._event("warn", note)
        actions = []
        # adaptive: with only the two scout ends there is nothing to compare yet, the first choice is the middle
        more = self._adapt_choose(None) if self.adaptive else self._extend_chain()
        if not more:
            self.state = "reviewing"
            actions.append("need_review")
        self._update_instruction(note=note)
        pend, self.pending = self.pending, []
        for m in pend:
            actions += self.handle(m)
        self.save()
        return actions

    def replan(self):
        if self.rail is None or self.roi is None:
            return "Scouting is not finished or there is no ROI; cannot plan"
        self.state = "planning"
        self._update_instruction()
        return None

    # ---------------------------------------------------------- adaptive view selection (coarse to fine)
    def _adapt_positions(self):
        """Measured rail positions of every position taken so far, sorted (mm)."""
        out = []
        for ti in self.order:
            if self._complete(ti):
                s = self._target_s(ti)
                out.append(float(s if s is not None else self.targets[ti]["mm"]))
        return sorted(out)

    def decide_job(self):
        """Quick light-field analysis of the views taken so far (background thread, about a second): ROI depth
        distribution, how much of the ROI can be measured, how well neighbouring views agree in each gap, and the
        disparity range that sets the sampling limit."""
        vd = self._views(("on",)) if self.cfg["projector"] else self._views(("main", "off", "on"))
        if len(vd) < 3:
            vd = self._views(("on", "main", "off"))
        n = len(vd)
        if n < 3 or self.roi is None or self.R_cam0 is None:
            return lambda: {"n_views": n}
        cfg, roi, sc = dict(self.cfg), self.roi, self.scout
        R0, u0 = self.R_cam0, self.R_cam0 @ self.rail.u
        K, dist = vd[0][3].preview_K, vd[0][3].dist
        proc_long = self.plan.proc_long

        def job():
            st = LightFieldStack([v[1] for v in vd], [v[0] for v in vd], [v[2] for v in vd], K, dist, R0, u0,
                                 cfg["adaptive_long"])
            long_ = max(st.size)
            if sc and sc.get("reliable"):
                k = long_ / cfg["proc_long"] / sc["baseline_mm"]
                lo, hi = sc["d_lo"] * k, sc["d_hi"] * k
                pad = 0.15 * (hi - lo) + 0.02 * hi
                lo, hi = max(lo - pad, 1e-3), hi + pad
            else:
                lo, hi = st.f / 2000.0, st.f / 250.0
            cons = st.consistency(roi, lo, hi, cfg)
            good = cons["good"]
            res = {"n_views": n, "s": [float(v[0]) for v in vd], "gap_scores": cons["gap_scores"],
                   "unreliable_frac": cons["unreliable_frac"], "textured_frac": cons["textured_frac"],
                   "good_frac": float(good.mean()), "conf_vis": cons["conf_vis"], "depth_vis": cons["depth_vis"]}
            if good.sum() >= 50:
                d = cons["d_best"][good]
                res["z_pct"] = [float(v) for v in np.percentile(st.f / np.maximum(d, 1e-6), [10, 50, 90])]
                # the quick analysis has n_depths planes: its depth percentiles move in steps of this relative size
                res["z_step_rel"] = float((hi - lo) / max(int(cfg["n_depths"]) - 1, 1) / max(float(np.median(d)), 1e-9))
                d3, d97 = np.percentile(d, [3, 97])
                # disparity change per mm of baseline at the planner's processing resolution (same unit as the scout's
                # kappa), measured from the reliably matched ROI pixels only
                res["kappa"] = float(max(d97 - d3, 1e-9) * proc_long / long_)
            return res
        return job

    def apply_decision(self, res):
        if self.state != "deciding":
            return []
        if res.get("conf_vis") is not None:
            self.adapt_cons = {"conf_vis": res.pop("conf_vis"), "depth_vis": res.pop("depth_vis")}
        return self._after_decision(res)

    def _after_decision(self, res):
        self.state = "capture"
        actions = []
        if not self._adapt_choose(res):
            self.state = "reviewing"
            actions.append("need_review")
        self._update_instruction(keep=True)
        pend, self.pending = self.pending, []
        for m in pend:
            actions += self.handle(m)
        self.save()
        return actions

    def _adapt_limit(self, res):
        """Sampling limit for the gaps. It starts as the planner's delta_max (two-view scout disparity); once enough
        views agree on the ROI depth range, the light-field estimate takes over (median of the last three, clipped to
        0.5-2x the scout value so one bad analysis cannot run away).
        Returns (delta_max mm, gap limit mm, widest gap in whole turns, source, light-field delta_max of this analysis)."""
        p, cfg = self.plan, self.cfg
        d_lf = None
        # the light-field range is trusted only when enough of the ROI is measured: a few edge pixels of a white
        # object give a noisy range
        if (res and res.get("kappa") and res["n_views"] >= int(cfg["adaptive_lf_views"])
                and res.get("good_frac", 0) >= cfg["adaptive_min_measured"]):
            d_lf = float(cfg["max_px_step"] / res["kappa"])
        dmax, src = p.delta_max_mm, "scout"
        trusted = [h["dmax_lf"] for h in self.adapt_hist if h.get("dmax_lf")] + ([d_lf] if d_lf else [])
        if trusted:
            # median of the last three trusted estimates; once trusted it stays (no flipping back to the scout value)
            dmax = float(np.clip(np.median(trusted[-3:]), 0.5 * p.delta_max_mm, 2.0 * p.delta_max_mm))
            src = "light field" + (f" of {res['n_views']} views" if d_lf else ", earlier views")
        k_max = max(1, int(math.floor(1.05 * dmax / self.pitch + 1e-9)))
        # a gap of k_max whole turns must pass despite the position scatter of the two photos
        lim = max(1.05 * dmax, (k_max + 0.4) * self.pitch)
        return dmax, lim, k_max, src, d_lf

    def _adapt_split(self, a, b, m, k_max, cur):
        """Split point of gap [a, b] that needs m pieces of at most k_max turns: j pieces on one side and m - j on the
        other (j = m // 2 or its mirror), at whole turns from the camera position cur and at least half a turn from
        both ends. Returns (signed whole turns from cur, slack mm before a side would need one more piece) or None."""
        p = self.pitch
        W, off = (b - a) / p, (cur - a) / p
        lo_n, hi_n = int(math.ceil(0.5 - off)), int(math.floor(W - 0.5 - off))
        if lo_n > hi_n:
            return None
        best = None
        for j in sorted({m // 2, m - m // 2}):
            want = W * j / m
            lo_ok, hi_ok = W - (m - j) * k_max - 0.4, j * k_max + 0.4
            for nt in range(lo_n, hi_n + 1):
                L = off + nt
                miss = max(lo_ok - L, L - hi_ok, 0.0)
                cost = (100.0 + miss if miss > 0 else 0.0) + abs(L - want) + 0.01 * abs(nt)
                if best is None or cost < best[0]:
                    best = (cost, nt, min(hi_ok - L, L - lo_ok) * p)
        return best[1], best[2]

    def _adapt_converged(self, entry):
        """The depth result has stopped changing: over the last three analyses the measured share of the ROI moved at
        most adaptive_conv_measured and the 10/50/90% ROI depth percentiles at most adaptive_conv_tol (or one depth
        plane of the quick analysis, its resolution). When almost nothing of the ROI can be measured (weak texture,
        reflections), a share that no longer grows also counts: more views do not help such an object, the projector
        does."""
        tol, tiny = float(self.cfg["adaptive_conv_tol"]), 0.05
        tol_meas = float(self.cfg["adaptive_conv_measured"])
        hist = [h for h in self.adapt_hist + [entry] if "good_frac" in h and h.get("n_analysed", 0) >= 3]
        if len(hist) < 3 or hist[-1] is not entry or entry["n_analysed"] < int(self.cfg["adaptive_lf_views"]):
            return False

        def same(h1, h2):
            if abs(h1["good_frac"] - h2["good_frac"]) > tol_meas + 1e-9:
                return False
            if h1["good_frac"] < tiny and h2["good_frac"] < tiny:
                return True
            if not (h1.get("z_pct") and h2.get("z_pct")):
                return False
            tz = max(tol, 1.05 * max(h1.get("z_step_rel", 0.0), h2.get("z_step_rel", 0.0)))
            return all(abs(x - y) <= tz * y for x, y in zip(h1["z_pct"], h2["z_pct"]))
        return same(hist[-1], hist[-2]) and same(hist[-2], hist[-3])

    @staticmethod
    def _adapt_pick(cands):
        """Among the gaps of the coarsest level, sweep the rail instead of zig-zagging: head for the end of the level
        that is cheaper to reach first, then go on in one direction. When both directions cost about the same, start
        where the neighbouring views disagree most. Returns the chosen candidate plus whether the score decided."""
        top = max(c[0] for c in cands)
        lv = [c for c in cands if c[0] == top]
        left, right = [c for c in lv if c[1] < 0], [c for c in lv if c[1] > 0]
        if not left or not right:
            side = left or right or lv
            return min(side, key=lambda c: abs(c[1])) + (False,)
        reach_l, reach_r = -min(c[1] for c in left), max(c[1] for c in right)
        span = reach_l + reach_r
        cost_l, cost_r = reach_l + span, reach_r + span
        near_l, near_r = max(left, key=lambda c: c[1]), min(right, key=lambda c: c[1])
        if abs(cost_l - cost_r) <= 0.1 * span:
            best = max((near_l, near_r), key=lambda c: c[4]["f"])
            return best + (near_l[4]["f"] != near_r[4]["f"],)
        return (near_l if cost_l < cost_r else near_r) + (False,)

    def _adapt_choose(self, res):
        """Choose the next position from the views taken so far, or stop. Returns True when a target was added.
        Every gap wider than the sampling limit is split coarse to fine: a gap that needs m pieces of at most k_max
        whole turns gets its next view at the piece boundary nearest its middle, so the final spacing is as even as
        whole turns allow and no view is wasted. Gap order: the widest level first (coarse to fine); within a level a
        sweep along the rail, starting where the two views disagree most after depth alignment (ghosting, occlusion,
        highlights) when both directions cost the same.
        It stops when every gap is within the limit, when the depth has converged and the gaps are nearly within it,
        or at the budget - not when a fixed number of views is reached."""
        cfg, p = self.cfg, self.pitch
        pos = self._adapt_positions()
        n = len(pos)
        dmax, lim, k_max, src, d_lf = self._adapt_limit(res)
        cur = self.last_pos if self.last_pos is not None else (pos[-1] if pos else 0.0)
        min_views, budget = int(cfg["min_views"]), int(cfg["budget"])
        an_s = res.get("s") if res else None
        an_g = res.get("gap_scores") if res else None
        med = float(np.median(an_g)) if an_g else 0.0
        gaps = []
        for a, b in zip(pos[:-1], pos[1:]):
            w = b - a
            over = w > lim
            m = max(2, int(math.ceil((w / p - 0.4) / k_max))) if over else 1
            f = 1.0
            if an_g and med > 0:
                # residual of the analysed gap that contains this one (in projector mode the analysis uses only the
                # projector-on views, so its gaps can be coarser)
                i = int(np.clip(np.searchsorted(an_s, 0.5 * (a + b)) - 1, 0, len(an_g) - 1))
                f = float(np.clip(an_g[i] / med, 0.25, 4.0))
            gaps.append({"a": a, "b": b, "w": w, "over": over, "m": m, "f": f})
        max_w = max((g["w"] for g in gaps), default=0.0)
        n_over = sum(g["over"] for g in gaps)
        entry = {"n_views": n, "delta_max_mm": dmax, "limit_mm": lim, "limit_from": src, "max_gap_mm": max_w,
                 "gaps_over": n_over, "dmax_lf": d_lf}
        if res:
            entry.update({k: res[k] for k in ("z_pct", "z_step_rel", "unreliable_frac", "textured_frac", "good_frac")
                          if k in res})
            entry["n_analysed"] = res.get("n_views", 0)
        conv = self._adapt_converged(entry)
        entry["converged"] = conv

        cands = []
        for g in gaps:
            if not (g["over"] or n < min_views):
                continue
            m = g["m"] if g["over"] else 2
            sp = self._adapt_split(g["a"], g["b"], m, k_max, cur)
            if sp is None:
                continue
            nt, slack = sp
            # strictly coarse to fine: every gap of one level (needing 2^L pieces) before the next, so stopping at any
            # time leaves an evenly covered rail
            level = int(math.ceil(math.log2(m))) if g["over"] else 0
            cands.append((level, nt, slack, m, g))
        left = sum(g["m"] - 1 for g in gaps) + max(0, min_views - n - sum(g["m"] - 1 for g in gaps))

        # once the depth has converged, gaps up to relax x delta_max are accepted: depth from many baselines no longer
        # changes, only the refocus blur would get slightly finer steps (relax px instead of 1 px between neighbours)
        relax_lim = max(float(cfg["adaptive_relax"]) * 1.05 * dmax, lim)
        stop = None
        if n >= budget:
            stop = f"the view budget ({budget}) is used up"
        elif n_over == 0 and n >= min_views:
            stop = f"every gap is within the sampling limit ({lim:.2f} mm)"
        elif conv and n >= min_views and max_w <= relax_lim:
            share = entry.get("good_frac", 1)
            pct = "under 1" if share < 0.01 else f"{share * 100:.0f}"
            what = (f"more views no longer add measurable depth (only {pct}% of the ROI can be measured)" if share < 0.05 else
                    f"the depth result stopped changing over the last 3 views (ROI depth and measured share "
                    f"{share * 100:.0f}% stable)")
            stop = (f"{what} and the widest gap {max_w:.2f} mm is within {cfg['adaptive_relax']:g}x delta_max "
                    f"({relax_lim:.2f} mm)")
        elif not cands:
            stop = "the remaining gaps are too narrow to split in whole turns"
        if res and "z_pct" in res:
            z = res["z_pct"]
            self._event("info", f"Analysis of {res['n_views']} views: ROI depth {z[0]:.0f} / {z[1]:.0f} / {z[2]:.0f} mm "
                                f"(10/50/90%), {res['good_frac'] * 100:.0f}% of the ROI measured; gap limit "
                                f"{lim:.2f} mm ({src})" + ("; depth converged" if conv else ""))
        elif res and res.get("n_views", 0) >= 3:
            self._event("warn", f"Analysis of {res['n_views']} views: too few reliably matched ROI pixels to measure the "
                                f"depth range; keeping the scout limit {lim:.2f} mm")

        if stop is not None:
            advice = ""
            if res and not cfg["projector"] and "textured_frac" in res:
                weak, unrel = 1 - res["textured_frac"], res["unreliable_frac"]
                why = []
                if weak > cfg["weak_tex_ratio"]:
                    why.append(f"{weak * 100:.0f}% of the ROI has too little texture")
                if unrel > cfg["reshoot_unreliable_frac"]:
                    why.append(f"{unrel * 100:.0f}% of the textured pixels are unreliable (reflections / occlusions)")
                if why:
                    txt = " and ".join(why)
                    advice = f". {txt[0].upper()}{txt[1:]}: more views cannot add depth there -> use the projector for this object"
            entry["stop"] = stop
            self.adapt_hist.append(entry)
            self.adapt_stop = stop + advice
            self.adapt_gaps = [(g["a"], g["b"], g["w"] > relax_lim) for g in gaps if g["over"]]
            self.adapt_left = 0
            self._event("ok", f"Adaptive capture finished with {n} views: {self.adapt_stop}")
            return False

        level, nt, slack, m, g, by_score = self._adapt_pick(cands)
        mm = cur + nt * p
        tol = max(cfg["pos_tol_mm"], min(self._tol_for(g["w"] / m), slack))
        if g["over"]:
            why = f"gap {g['a']:.1f}-{g['b']:.1f} mm is {g['w']:.1f} mm wide, limit {lim:.2f} mm"
            if by_score and g["f"] >= 1.3:
                why += "; the views there disagree most"
        else:
            why = f"at least {min_views} views are needed for a smooth refocus blur"
        n_plan = sum(1 for i in self.order if self.targets[i]["kind"] == "plan")
        on = (n_plan + 1) % max(1, int(cfg["proj_every"])) == 0
        # head / k: "nt whole turns from here", so the target follows mm-per-turn updates like the chained targets
        t = self._target(mm, "plan", tol=tol, head=cur, k=-nt, on=on)
        t["why"] = why
        self.targets.append(t)
        self.order.append(len(self.targets) - 1)
        entry.update(choice_mm=mm, turns=nt, why=why, left=left)
        self.adapt_hist.append(entry)
        self.adapt_gaps = [(g2["a"], g2["b"], g2["w"] > relax_lim) for g2 in gaps if g2["over"]]
        self.adapt_left = max(1, left)
        self._event("info", f"Next view at {mm:.1f} mm ({nt:+d} turns): {why}")
        return True

    # ---------------------------------------------------------- extra-view check (slow, background thread)
    def _views(self, prefer):
        out = []
        for ti in self.order:
            m, sh = self._target_meas(ti, prefer)
            if m is None or sh is None or sh.get("s_mm") is None or m.preview is None:
                continue
            out.append((sh["s_mm"], m.preview, self.R_of.get(sh["id"], self.R_ref), m))
        out.sort(key=lambda v: v[0])
        return out

    def review_job(self, allow_extra=None):
        # automatic extra views only once. Fixed spacing is the control group / dense reference: only advise.
        # Adaptive selection already decided view by view when to stop: the check only advises
        auto = self.review_round == 0 and self.cfg["plan_mode"] != "fixed" and not self.adaptive
        allow = auto if allow_extra is None else allow_extra
        vr = self._views(("main", "off", "on"))
        vd = self._views(("on",)) if self.cfg["projector"] else vr
        if len(vd) < 3:
            vd = self._views(("on", "main", "off"))
        if len(vd) < 2:
            return lambda: {"cons": None, "extras": [], "why": "fewer than 2 usable views, extra-view check skipped",
                            "n_views": len(vd), "refocus": None}
        cfg, roi, plan, pitch = dict(self.cfg), self.roi, self.plan, self.pitch
        if self.adaptive and plan is not None and self.adapt_hist:
            # judge the gaps against the limit the adaptive selection used (light-field estimate), not the scout's
            plan = replace(plan, delta_max_mm=self.adapt_hist[-1]["delta_max_mm"])
        R0, u0 = self.R_cam0, self.R_cam0 @ self.rail.u      # reference orientation = first scout camera
        sc = self.scout
        K, dist = vd[0][3].preview_K, vd[0][3].dist
        proc_long = plan.proc_long if plan else cfg["proc_long"]
        base_long = cfg["proc_long"]
        adaptive_stop = self.adapt_stop if self.adaptive else None

        def job():
            st = LightFieldStack([v[1] for v in vd], [v[0] for v in vd], [v[2] for v in vd], K, dist, R0, u0,
                                 cfg["review_long"])
            if sc and sc.get("reliable"):
                k = cfg["review_long"] / base_long / sc["baseline_mm"]
                lo, hi = sc["d_lo"] * k, sc["d_hi"] * k
                pad = 0.15 * (hi - lo) + 0.02 * hi
                lo, hi = max(lo - pad, 1e-3), hi + pad
            else:
                lo, hi = st.f / 2000.0, st.f / 250.0
            cons = st.consistency(roi, lo, hi, cfg)
            s_sorted = [v[0] for v in vd]
            extras, why = decide_extras(cons, s_sorted, pitch, plan, cfg)
            if adaptive_stop and not allow:
                # the adaptive selection already judged view by view when to stop; repeating it here would only confuse
                extras, why = [], f"adaptive selection: {adaptive_stop}"
            if not allow and extras:
                why += " (advice only, no automatic extra views; click \"Check for extra views\" if wanted)"
                extras = []
            rf = LightFieldStack([v[1] for v in vr], [v[0] for v in vr], [v[2] for v in vr], K, dist, R0, u0,
                                 cfg["cache_long"])
            scale = rf.f / st.f
            return {"cons": cons, "extras": extras, "why": why, "n_views": len(vd), "proc_long": proc_long,
                    "refocus": rf, "delta_range": (lo * scale, hi * scale),
                    "delta_focus": rf.f / cons["z_median"], "roi": roi}
        return job

    def apply_review(self, res):
        if self.state != "reviewing":
            return []
        self.review = res
        self.review_round += 1
        cons = res["cons"]
        self._event("info", f"Extra-view check: {res['why']}")
        if cons is not None:
            self._event("info", f"Correspondence: mean confidence of textured pixels {cons['conf_mean']:.2f}, "
                                f"ROI median depth about {cons['z_median']:.0f} mm")
        new = []
        for mid, gap in res["extras"]:
            if any(abs(self.targets[ti]["mm"] - mid) < 0.25 * gap for ti in self.order):
                continue
            self.targets.append(self._target(mid, "extra", tol=self._tol_for(gap / 2)))
            new.append(len(self.targets) - 1)
        if new:
            cur = self.last_pos if self.last_pos is not None else 0.0
            up = np.mean([self.targets[i]["mm"] for i in new]) >= cur
            new.sort(key=lambda i: self.targets[i]["mm"], reverse=not up)
            self.order += new
            self.state = "capture_extra"
        else:
            self.state = "done"
            self._event("ok", "Set complete. The photo list is in _lf_log/views.csv")
        self._update_instruction()
        self.save()
        return []

    def request_review(self):
        if self.state not in ("capture", "capture_extra", "done") or self.rail is None:
            return "The extra-view check needs the scout and the plan first"
        if len(self._views(("on", "main", "off"))) < 3:
            return "At least 3 accepted views are needed"
        self.state = "reviewing"
        self._update_instruction()
        return None

    def finish(self):
        """Skip the extra views not yet taken and finish the set. During adaptive capture: stop here (the GUI then runs
        the final check for the refocus preview)."""
        if self.state == "capture" and self.adaptive:
            # keep a position whose projector-off photo is already taken (projector mode), drop the untaken target
            self.order = [i for i in self.order if self.targets[i]["kind"] != "plan" or self.targets[i]["filled"]]
            n = len(self._adapt_positions())
            self.adapt_stop = f"the operator finished the set early ({n} views)"
            self.adapt_left = 0
            self._event("warn", f"Adaptive capture stopped by the operator after {n} views")
            self.state = "reviewing"
            self._update_instruction()
            self.save()
            return None
        if self.state != "capture_extra":
            return "Only possible during the extra views"
        n = sum(1 for i in self.order if self.targets[i]["kind"] == "extra" and not self._complete(i))
        self.order = [i for i in self.order if self.targets[i]["kind"] != "extra" or self._complete(i)]
        self.state = "done"
        self._event("warn", f"Skipped the remaining {n} extra views; set finished")
        self._update_instruction()
        self.save()
        return None

    def fail_busy(self, msg):
        """Do not hang when a background job fails: a failed plan falls back to even spacing, a failed check finishes."""
        self._event("bad", f"Background job failed: {msg}")
        if self.state == "planning":
            plan = plan_fallback(self.T, self.pitch, self.cfg, "planning failed: " + msg.splitlines()[-1])
            return self.apply_planning({"scout": {"reliable": False, "msg": "planning failed"}, "plan": plan})
        if self.state == "deciding":
            # the quick analysis failed: choose from the positions alone (widest gap over the scout limit first)
            return self._after_decision(None)
        if self.state == "reviewing":
            self.state = "done"
            self._update_instruction()
            self.save()
        return []

    # ---------------------------------------------------------- manual actions
    def can_force_last(self):
        """The last photo was rejected and accepting it makes sense. Unreadable photos or scout photos without a board
        would give no position."""
        last = self.shots[-1] if self.shots else None
        if last is None or last.get("decision") != "reject":
            return False
        m = self.meas.get(last["id"])
        return m is not None and m.ok and (m.board_ok or last.get("kind") != "scout")

    def force_accept_last(self):
        if not self.can_force_last():
            return "This photo cannot be accepted: without the chessboard the camera position cannot be measured; please retake", []
        shot = self.shots.pop()
        m = self.meas.pop(shot["id"])
        self.overrides["accept"].append(m.name)
        self._event("warn", f"Accepted manually: {m.name}")
        # judge it again with the same instruction (otherwise "turns" would be 0 and this step would not teach the pitch)
        self.instr["move_turns"], self.instr["current_mm"] = shot.get("cmd_turns"), shot.get("from_mm")
        return None, self.handle(m)

    def void_last(self):
        for shot in reversed(self.shots):
            if shot.get("decision") != "accept":
                continue
            if shot.get("kind") == "scout":
                return "Scout photos cannot be discarded alone: click \"Restart this set\""
            if self.state in ("planning", "deciding", "reviewing"):
                return "Busy in the background, try again in a moment"
            self.overrides["void"].append(shot["file"])
            self._void_shot(shot)
            return None
        return "No photo to discard"

    def _void_shot(self, shot, quiet=False):
        ti = shot["target"]
        tgt = self.targets[ti]
        tgt["filled"].pop(shot["slot"], None)
        shot["decision"] = "void"
        if tgt["kind"] == "plan" and ti in self.order:
            # later untaken targets on the chain depend on its position and are dropped too; after the retake the chain
            # continues from the real position
            pos = self.order.index(ti)
            self.order = self.order[:pos + 1] + [i for i in self.order[pos + 1:] if self._complete(i)]
        if self.state in ("reviewing", "done"):
            self.state = "capture_extra" if tgt["kind"] == "extra" else "capture"
        if not quiet:
            self._event("warn", f"Discarded {shot['file']}; retake at {tgt['mm']:.1f} mm")
            self._csv_write(shot)
            self._update_instruction()
            self.save()

    def attach_raw(self, raw_path):
        # over WiFi the CR3 often arrives after the JPEG; attach it to its photo
        name = os.path.basename(raw_path)
        stem = os.path.splitext(name)[0].lower()
        self._late_raw[stem] = name
        for sh in reversed(self.shots):
            if os.path.splitext(sh["file"])[0].lower() == stem:
                sh["raw"] = name
                self.save()
                return

    def update_cfg(self, cfg):
        old_proj = self.cfg["projector"]
        for k in cfg:
            if k not in ("board_cols", "board_rows", "square_mm", "scout_turns", "mm_per_turn"):
                self.cfg[k] = cfg[k]
        if old_proj != self.cfg["projector"]:
            self._switch_projector(self.cfg["projector"])
        self._update_instruction()
        self.save()

    def _switch_projector(self, on):
        # projector mode switched on: plain photos count as projector-off; switched off: the reverse, projector-on
        # photos are no longer needed
        a, b = ("main", "off") if on else ("off", "main")
        for t in self.targets:
            if a in t["filled"]:
                t["filled"][b] = t["filled"].pop(a)
            if not on:
                t["filled"].pop("on", None)
        if a in self.refs:
            self.refs[b] = self.refs.pop(a)
        for sh in self.shots:
            if sh.get("slot") == a:
                sh["slot"] = b
        if self.state == "done" and self.current()[0] is not None:
            self.state = "capture"
        self._event("info", "Projected-texture mode " + ("on: each position gets a projector-off and a projector-on photo" if on else "off"))

    # ---------------------------------------------------------- instructions
    def _move_text(self, delta_mm, tol=None):
        """Returns (action, explanation, signed turns). Whole turns when they land within tolerance, otherwise quarter
        turns; empty action when no cranking is needed.
        The measured backlash is only 0.04 mm, so crank straight to the target, no "overshoot and come back"."""
        q = round(delta_mm / self.pitch * 4) / 4
        whole = round(delta_mm / self.pitch)
        if tol is not None and abs(delta_mm - whole * self.pitch) <= 0.6 * tol:
            q = float(whole)
        if q == 0:
            return "", f"position reached (off by {delta_mm:+.2f} mm)", 0.0
        cw, ccw = self._dir_names()
        word = cw if q > 0 else ccw
        unit = "turn" if abs(q) <= 1 else "turns"
        return f"Crank {abs(q):g} {unit} {word}", f"camera {self._cam_word(q > 0)} {abs(delta_mm):.2f} mm", q

    def _eta(self, positions_left):
        """Estimate the minutes left from the real intervals between the recent photos of this set."""
        ts = [sh["t"] for sh in self.shots if sh.get("t") and sh.get("state") in ("capture", "capture_extra")]
        if len(ts) < 3:
            return ""
        per_photo = float(np.median(np.diff(ts[-7:])))
        per_pos = 1 + 1 / max(1, int(self.cfg["proj_every"])) if self.cfg["projector"] else 1
        mins = per_photo * per_pos * positions_left / 60
        return f" (~{mins:.0f} min)" if mins >= 1 else " (< 1 min)"

    @staticmethod
    def _shoot_action(slot):
        # the projector window is switched by the program, the operator does not touch the projector; only say which
        return {"main": "Shoot", "off": "Shoot (projector OFF)", "on": "Shoot (projector ON)"}[slot]

    @staticmethod
    def _shoot_hint(slot):
        return "Dots are projected automatically; do not touch the camera, shoot" if slot == "on" else "Let go, wait 2 s, then shoot"

    def _update_instruction(self, reject=None, accepted=False, warns=None, note=None, keep=False):
        """The GUI shows one thing at a time: title = current stage, action = what to do now, hint = one more line,
        verdict = result of the last photo. Detailed numbers go to the details window.
        keep: keep the verdict of the last photo (the next instruction arrives a moment after it was judged)."""
        ti, slot = self.current()
        cw, _ = self._dir_names()
        action, hint, move, target_mm = "", "", 0.0, None
        st = self.state
        first_slot = ti is not None and not self.targets[ti]["filled"]
        if st == "scout_start" and reject and self._board_hint:
            title = "Scout 1 / 2"
            action = "Fix the chessboard settings first"
            hint = "Details -> Settings: set the inner corners and square size, save, then click Stop and Start"
        elif st == "scout_start":
            title = "Scout 1 / 2"
            action = "Move to one end of the rail, then shoot" if first_slot else self._shoot_action(slot)
            hint = "Clamp locked; background chessboard fixed and fully in frame" if first_slot else self._shoot_hint(slot)
        elif st == "need_roi":
            title = "Select the ROI"
            action = "Drag a box on the photo"
            hint = "Box the object to reconstruct tightly; leave out the background wall"
        elif st == "scout_end":
            title = "Scout 2 / 2"
            tried = any(sh.get("target") == ti for sh in self.shots)
            if first_slot and not tried:
                action = f"Crank {self.T} turns {cw}, then shoot"
                hint = f"to the other end (about {self.T * self.nominal_pitch:.0f} mm); hold the rail base while cranking. {self._shoot_hint(slot)}"
                move = float(self.T)
            elif first_slot and self._pitch_bad and self.last_pos is not None:
                action, hint, move = self._move_text(self.T * self.nominal_pitch - self.last_pos)
                action = action or self._shoot_action(slot)
            elif reject and slot == "on" and self.rail is not None and self.last_pos is not None:
                # the projector-on photo is not where the projector-off one was: crank back (_check_same_spot set the target)
                action, hint, move = self._move_text(self.targets[ti]["mm"] - self.last_pos, self._tol_for(self.pitch))
                if action:
                    hint = f"{hint}, back to the projector-off position. {self._shoot_hint(slot)}"
                else:
                    action, hint = self._shoot_action(slot), self._shoot_hint(slot)
            else:
                action = "No cranking - " + self._shoot_action(slot)
                hint = self._shoot_hint(slot)
        elif st == "planning":
            title = "Planning"
            action = "Computing..."
            hint = "disparity range and capture plan"
        elif st == "deciding":
            title = "Choosing the next view"
            action = "Analysing..."
            hint = f"comparing the {len(self._adapt_positions())} views taken so far"
        elif st in ("capture", "capture_extra"):
            tgt = self.targets[ti]
            if st == "capture" and self.adaptive:
                n_now = len(self._adapt_positions())
                left = self.adapt_left or 1
                # upper bound from the strict limit; the analysis usually stops earlier
                title = f"Adaptive view {n_now + 1} - up to {left} more" + self._eta(left)
            elif st == "capture":
                done = sum(1 for i in self.order if self.targets[i]["kind"] == "plan" and self._complete(i))
                left = 1 + len(self.future_targets())
                title = f"Capture {done + 1} - about {left} left" + self._eta(left)
            else:
                group = [i for i in self.order if self.targets[i]["kind"] == "extra"]
                k = sum(1 for i in group if self._complete(i)) + 1
                title = f"Extra view {k} / {len(group)}"
            target_mm = tgt["mm"]
            # the last photo for this target gave no position (board covered): the camera is probably in place already,
            # and last_pos is older; issuing "crank N turns" from it again would make the operator crank twice
            last = self.shots[-1] if self.shots else None
            blind = last is not None and last.get("target") == ti and last.get("s_mm") is None
            if blind:
                action = "No cranking - " + self._shoot_action(slot)
                hint = "Move whatever covers the chessboard; the position will be measured again"
            elif first_slot or reject:
                if self.last_pos is not None:
                    tol = tgt["tol"] if tgt["tol"] is not None else self._tol_for(self.pitch)
                    action, hint, move = self._move_text(target_mm - self.last_pos, tol)
                if action:
                    hint = f"{hint}. {self._shoot_hint(slot)}"
                else:
                    action = self._shoot_action(slot)
            else:
                action, hint = self._shoot_action(slot), self._shoot_hint(slot)
            if tgt.get("why") and first_slot and not reject:
                hint = f"Why here: {tgt['why']}\n{hint}"
        elif st == "reviewing":
            title = "Checking"
            action = "Checking..."
            hint = "looking for parts of the ROI that need more views"
        else:
            title = "Done"
            n_acc = sum(1 for sh in self.shots if sh.get("decision") == "accept")
            n_rej = sum(1 for sh in self.shots if sh.get("decision") == "reject")
            action = "Set complete"
            hint = f"{n_acc} accepted, {n_rej} retakes; click \"Export results\""
            if self.adaptive and self.adapt_stop:
                hint = (f"{len(self._adapt_positions())} views. Stop reason: {self.adapt_stop.split('. ')[0]}\n"
                        + hint)

        verdict, level = "", ""
        if reject:
            verdict, level = "x Retake\n" + "\n".join(reject), "bad"
            if warns:
                verdict += "\n" + "\n".join(warns)
        elif accepted and warns:
            verdict, level = "OK, but note:\n" + "\n".join(warns), "warn"
        elif accepted:
            verdict, level = "OK - last photo accepted", "ok"
        if note:
            verdict, level = (verdict + "\n" + note).strip(), "warn"
        if keep and not (reject or accepted or note):
            verdict, level = self.instr.get("verdict", ""), self.instr.get("level", "")
        if st == "done" and self.adaptive and self.adapt_stop and ". " in self.adapt_stop and not verdict:
            # weak texture / reflections: the projector advice stays visible on the final screen
            verdict, level = self.adapt_stop.split(". ", 1)[1], "warn"
        self.seq += 1
        proj = None
        if self.cfg["projector"]:
            shooting = st in ("scout_start", "scout_end", "capture", "capture_extra")
            proj = "on" if slot == "on" and shooting else "off"
        self.instr = {"seq": self.seq, "state": st, "title": title, "action": action, "hint": hint,
                      "verdict": verdict, "level": level, "slot": slot,
                      "target_mm": target_mm, "target_turns": None if target_mm is None else self.turns(target_mm),
                      "move_turns": move, "projector": proj, "current_mm": self.last_pos, "pitch": self.pitch}

    # ---------------------------------------------------------- statistics, description, saving
    def rail_stats(self):
        acc = [sh for sh in self.shots if sh.get("decision") == "accept" and sh.get("s_mm") is not None]
        if self.rail is None or len(acc) < 2:
            return None
        ps = np.array(self.pitch_samples, float)
        off = [sh["off_axis_mm"] for sh in acc if sh.get("off_axis_mm") is not None]
        rot = [sh["cam_rot_deg"] for sh in acc if sh.get("cam_rot_deg") is not None]
        return {"n_moves": len(ps) - 1, "mm_per_turn": self.pitch, "scout_mm_per_turn": float(ps[0]),
                "spread": float(ps[1:].std()) if len(ps) > 2 else None,
                "off_axis_max": float(max(off)) if off else None, "rot_max": float(max(rot)) if rot else None,
                "board_moves": len(self.board_moves), "camera_turns": len(self.cam_turns)}

    def describe(self):
        L = [f"Folder: {self.folder}", f"Intrinsics: {self.intr.describe()}", f"State: {STATE_NAMES[self.state]}"]
        if self.rail:
            L.append(f"Rail: scout baseline {self.rail.baseline:.2f} mm / {self.T} turns; {self.pitch:.4f} mm per turn"
                     f" (scout {self.pitch_samples[0]:.4f}, updated by {len(self.pitch_samples) - 1} measured steps, nominal {self.nominal_pitch})")
            L.append("Scene tracking: " + (f"{self.tracker.ready_points()} background points" if self.tracker else "not set up (too few background points)"))
        if self.board_moves:
            L.append("Background chessboard moved at " + ", ".join(f"{b['file']} ({b['deg']:.2f} deg, {b['diff_mm']:+.2f} mm)"
                                              for b in self.board_moves) + "; re-anchored from the scene")
        if self.cam_turns:
            L.append("Camera turned at " + ", ".join(f"#{c['shot']} ({c['deg']:.2f} deg)" for c in self.cam_turns))
        if self.texture:
            L.append(f"ROI weak texture {self.texture['weak_ratio'] * 100:.0f}%"
                     f" (> {self.cfg['weak_tex_ratio'] * 100:.0f}%: projector recommended)")
        if self.scout:
            sc = self.scout
            if sc.get("reliable"):
                L.append(f"Scout disparity (long side {self.cfg['proc_long']}): {sc['d_lo']:.1f}-{sc['d_hi']:.1f} px, "
                         f"ROI depth about {sc['z_near']:.0f}-{sc['z_far']:.0f} mm, {sc['valid_frac'] * 100:.0f}% matched")
            if sc.get("msg"):
                L.append("  ! " + sc["msg"])
        if self.plan:
            p = self.plan
            k, step = self._chain_step()
            grid = (f"  an even grid would need about {p.n_views} views every {p.step_turns} turns (reference only); "
                    if self.adaptive else
                    f"  planned about {p.n_views} views every {p.step_turns} turns; now {k} turns per step ({step:.2f} mm), ")
            L += ["", f"Planning: {OPTION_NAMES[p.option]}", grid + f"offline processing long side {p.proc_long} px"]
            if np.isfinite(p.delta_max_mm):
                L.append(f"  sampling limit delta_max = {p.delta_max_mm:.2f} mm")
            if p.synth_per_gap:
                L.append(f"  {p.synth_per_gap} views to synthesize between each pair")
            L += ["  " + x for x in p.notes]
        if self.adaptive:
            L += ["", "Adaptive view selection (each position chosen from the views before it):"]
            for h in self.adapt_hist:
                z = h.get("z_pct")
                head = (f"  {h['n_views']:2d} views, limit {h['limit_mm']:.2f} mm ({h['limit_from']})"
                        + (f", ROI depth {z[1]:.0f} mm, {h.get('good_frac', 0) * 100:.0f}% measured" if z else ""))
                tail = (f" -> next {h['choice_mm']:.1f} mm ({h['turns']:+d} turns): {h['why']}" if "choice_mm" in h
                        else f" -> stop: {h.get('stop', '')}")
                L.append(head + tail)
            if self.adapt_stop:
                L.append(f"  Result: {self.adapt_stop}")
        if self.review:
            c = self.review["cons"]
            L += ["", f"Extra-view check: {self.review['why']}"]
            if c is not None:
                L.append(f"  unreliable pixels {c['unreliable_frac'] * 100:.1f}%, mean confidence {c['conf_mean']:.2f}, "
                         f"ROI median depth {c['z_median']:.0f} mm")
        return "\n".join(L)

    def _csv_init(self):
        new = not os.path.exists(self.csv_path)
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if not new:
                    w.writerow([f"# new session {self.created}"])
                # a header row for every session: logs of older versions have other columns, so appending stays aligned
                w.writerow(CSV_FIELDS)
        except OSError as e:
            self._write_failed("capture_log.csv", e)

    def _write_failed(self, name, err):
        # a log that cannot be written must not stop the capture: Excel or a virus scanner may lock the file. The photos
        # are safe; write next time
        self._event("warn", f"{name} is in use by another program and was not written this time (written later once "
                            f"Excel etc. is closed): {err}")

    def _csv_write(self, shot):
        row = dict(shot)
        row.update(time=time.strftime("%Y-%m-%d %H:%M:%S"), reasons="; ".join(shot.get("reasons", [])),
                   warnings="; ".join(shot.get("warnings", [])))
        self._csv_backlog.append(row)
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.DictWriter(f, CSV_FIELDS, extrasaction="ignore").writerows(self._csv_backlog)
            self._csv_backlog = []
        except OSError as e:
            self._write_failed("capture_log.csv", e)

    def save(self):
        views = []
        for ti in self.order:
            t = self.targets[ti]
            for slot, sid in t["filled"].items():
                sh = self._shot_by_id(sid)
                views.append({"file": sh["file"], "raw": sh.get("raw", ""), "slot": slot, "kind": t["kind"],
                              "target_mm": _num(t["mm"]), "s_mm": sh.get("s_mm"),
                              "turns": _num(self.turns(sh["s_mm"]), 3) if sh.get("s_mm") is not None else None,
                              "off_axis_mm": sh.get("off_axis_mm"), "cam_rot_deg": sh.get("cam_rot_deg"),
                              "method": sh.get("method"),
                              "R_anchor": np.asarray(self.R_of[sid]).round(8).tolist() if sid in self.R_of else None})
        views.sort(key=lambda v: (v["s_mm"] if v["s_mm"] is not None else 1e9, v["slot"]))
        sc = {k: v for k, v in (self.scout or {}).items() if k != "vis"}
        rv = None
        if self.review:
            c = self.review["cons"] or {}
            rv = {"why": self.review["why"], "extras": self.review["extras"],
                  "unreliable_frac": c.get("unreliable_frac"), "conf_mean": c.get("conf_mean"),
                  "z_median": c.get("z_median"), "gap_scores": c.get("gap_scores")}
        d = {"version": 2, "created": self.created, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
             "folder": self.folder, "state": self.state, "settings": self.cfg, "roi": self.roi,
             "intrinsics": {"path": self.intr.path, "K": self.intr.K.tolist(), "dist": self.intr.dist.tolist(),
                            "image_size": self.intr.size, "calibrated": self.intr.calibrated},
             "pitch_mm_per_turn": self.pitch, "pitch_samples": self.pitch_samples,
             "rail": self.rail.to_dict() if self.rail else None,
             "anchor": {"R_cam0": None if self.R_cam0 is None else self.R_cam0.tolist(),
                        "M": self.M.tolist(), "c": self.c.tolist()},
             "board_moves": self.board_moves, "camera_turns": self.cam_turns,
             "plan": self.plan.to_dict() if self.plan else None, "chain": self.chain, "scout": sc, "review": rv,
             "adaptive": {"on": self.adaptive, "stop": self.adapt_stop, "history": self.adapt_hist},
             "rail_stats": self.rail_stats(), "targets": self.targets, "order": self.order,
             "views": views, "shots": self.shots, "overrides": self.overrides, "instruction": self.instr}
        tmp = self.json_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=1, default=_json_default)
            # on Windows os.replace fails while another program has the target open; retry a few times
            for attempt in range(5):
                try:
                    os.replace(tmp, self.json_path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05)
        except OSError as e:
            self._write_failed("session.json", e)
        try:
            with open(os.path.join(self.log_dir, "views.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, ["file", "raw", "slot", "kind", "target_mm", "s_mm", "turns", "off_axis_mm",
                                       "cam_rot_deg", "method"], extrasaction="ignore")
                w.writeheader()
                w.writerows(views)
        except OSError as e:
            self._write_failed("views.csv", e)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)
