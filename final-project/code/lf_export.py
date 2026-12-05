# -*- coding: utf-8 -*-
"""
Light-field closed-loop capture - export: turn a set of views into material that shows the result clearly

  refocus_sweep.gif / .mp4   focal plane sweeping slowly from near to far and back (synthetic-aperture refocusing)
  parallax.gif               the views played back and forth along the rail, showing relative motion (parallax)
  depth.png                  depth map + colour bar (mm); grey = no texture or unreliable
  panel.png                  everything in one image: single photo / focus on object / focus on background / depth
  epi.png                    epipolar-plane image: one pixel row from every view stacked; steeper = nearer
  timeline.png               the closed loop: measured position of every photo, its verdict, when the board moved
  pointcloud.ply             3D points of reliable pixels (opens in MeshLab / CloudCompare)
  summary.json               key numbers

Usage:
  in the GUI, click "Export results" when the set is complete
  python lf_export.py --folder "../data/run1"               use the views and positions stored in session.json
  python lf_export.py --folder "../data/run1" --reanalyze   re-analyse the whole set with the current algorithm
                                                            (for logs written by an older version; old logs stay untouched)
Output goes to <folder>/_lf_log/export_<time>/.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from lf_analysis import CaptureSession, LightFieldStack, local_std, measure_photo, roi_box, tenengrad
from lf_common import (LOG_DIRNAME, Intrinsics, board_object_points, imwrite_unicode, list_images, load_settings,
                       outer_corner_polygon, resolve_path)

FONT_PATHS = ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/msyh.ttc")


# ------------------------------------------------------------------ data from the session
def _pose(m):
    return (m.R.copy(), m.tvec.copy()) if m is not None and m.board_ok else None


def _board_info(cfg):
    pattern = (int(cfg["board_cols"]), int(cfg["board_rows"]))
    return {"obj": board_object_points(*pattern, cfg["square_mm"]).astype(np.float64), "pattern": pattern}


def snapshot(S):
    """Copy what the export needs in the main thread; the background thread only touches this copy."""
    if S.rail is None or S.R_cam0 is None:
        raise ValueError("Scouting is not finished; there are no views to export")
    vr = S._views(("main", "off", "on"))         # refocusing uses the photos without projection
    # depth: in projector mode use only projector-on photos (not every position has one; mixing in projector-off
    # photos weakens matching on weak texture)
    vd = S._views(("on",)) if S.cfg["projector"] else vr
    if len(vd) < 3:
        vd = vr
    if len(vr) < 3:
        raise ValueError(f"Only {len(vr)} views; at least 3 are needed")
    m0 = vr[0][3]
    z_range = (S.scout["z_near"], S.scout["z_far"]) if S.scout and S.scout.get("reliable") else None
    return {"views": [(s, img, R) for s, img, R, _ in vr], "views_depth": [(s, img, R) for s, img, R, _ in vd],
            "poses": [_pose(m) for *_, m in vr], "poses_depth": [_pose(m) for *_, m in vd],
            "board": _board_info(S.cfg),
            "K": m0.preview_K, "dist": m0.dist, "R0": S.R_cam0, "u0": S.R_cam0 @ S.rail.u, "roi": S.roi,
            "z_range": z_range, "shots": [dict(sh) for sh in S.shots], "pitch": S.pitch,
            "pitch_scout": S.pitch_samples[0] if S.pitch_samples else S.pitch,
            "board_moves": list(S.board_moves), "baseline": S.rail.baseline, "weak_tex_std": S.cfg["weak_tex_std"],
            "projector": bool(S.cfg["projector"]), "folder": S.folder}


def export_job(S, out_dir=None):
    """For the GUI: take the snapshot in the main thread and return the function to run in the background."""
    snap = snapshot(S)
    out = out_dir or os.path.join(S.folder, LOG_DIRNAME, "export_" + time.strftime("%Y%m%d_%H%M%S"))
    return lambda: export(snap, out)


# ------------------------------------------------------------------ drawing helpers
def _font(size):
    from PIL import ImageFont
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def label(img, text, sub=None):
    """Add a black title band with white text above the image (drawn with PIL for good font rendering)."""
    from PIL import Image, ImageDraw
    h, w = img.shape[:2]
    fs = max(16, w // 42)
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    band = fs + 14 + (int(fs * 0.8) + 4 if sub else 0)
    dr.rectangle([0, 0, w, band], fill=(0, 0, 0))
    dr.text((10, 5), text, font=_font(fs), fill=(255, 255, 255))
    if sub:
        dr.text((10, fs + 10), sub, font=_font(int(fs * 0.8)), fill=(200, 200, 200))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _gain(img):
    # RAW decoding has no auto brightness and looks dark; use one gain for all frames so brightness does not flicker
    return float(min(230.0 / max(float(np.percentile(img[::4, ::4], 99.5)), 1.0), 4.0))


def _bright(img, g):
    return img if g < 1.05 else np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


def _even(img):
    h, w = img.shape[:2]
    return img[: h - h % 2, : w - w % 2]


def _resize_w(img, w):
    return cv2.resize(img, (w, int(round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)


def _write_gif(path, frames_bgr, width, duration):
    import imageio.v2 as imageio
    imageio.mimsave(path, [cv2.cvtColor(_resize_w(f, width), cv2.COLOR_BGR2RGB) for f in frames_bgr],
                    duration=duration, loop=0)


def _write_mp4(path, frames_bgr, fps):
    import imageio.v2 as imageio
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=1) as wr:
        for f in frames_bgr:
            wr.append_data(cv2.cvtColor(_even(f), cv2.COLOR_BGR2RGB))


# ------------------------------------------------------------------ computation
def valid_crop(st, frac=0.98):
    """Rectified views have black borders (rotation, undistortion). Crop to the area every view covers."""
    ok = np.min([w > 0.5 for w in st.weights], axis=0)
    rows = np.where(ok.mean(1) > frac)[0]
    cols = np.where(ok.mean(0) > frac)[0]
    if len(rows) < 10 or len(cols) < 10:
        return 0, 0, st.size[0], st.size[1]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def depth_volume(st, z_lo, z_hi, scale=0.5, weak_std=3.0, step_px=0.25, max_planes=320, win=7):
    """Whole-image correspondence cue: align all views for each focus distance; the distance with the smallest
    variance across views is the pixel's depth. Returns depth (mm), confidence, reliable mask and the plane depths,
    at size st.size * scale.

    Planes are spaced uniformly in disparity (not depth): neighbouring planes differ by step_px pixels in the views at
    the aperture edge, and a parabola fit interpolates between planes.
    Previously 48 log-spaced depth planes were used, 5-8% apart; an object got only a dozen depth values and the
    point cloud looked like stacked cards.
    On the real runs A / B the chessboard depth error (PnP plane as ground truth) fell from 2.1-2.5% to 0.15-0.23%."""
    w, h = st.size
    ws, hs = int(round(w * scale)), int(round(h * scale))
    grays = [cv2.resize(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (ws, hs), interpolation=cv2.INTER_AREA).astype(np.float32)
             for v in st.views]
    wts = [cv2.resize(wt, (ws, hs), interpolation=cv2.INTER_AREA) for wt in st.weights]
    xs = np.asarray(st.x_mm, np.float64)
    d_lo, d_hi = st.f / z_hi, st.f / z_lo          # px/mm (at the resolution of st)
    n = int(np.clip(np.ceil((d_hi - d_lo) * np.abs(xs).max() / step_px) + 1, 16, max_planes))
    deltas = np.linspace(d_lo, d_hi, n)
    cost = np.empty((n, hs, ws), np.float32)
    cover = np.empty((n, hs, ws), np.uint8)
    for i, dl in enumerate(deltas):
        d = dl * scale
        s1 = np.zeros((hs, ws), np.float32)
        s2 = np.zeros_like(s1)
        cnt = np.zeros_like(s1)
        for g, wt, xk in zip(grays, wts, xs):
            M = np.float32([[1, 0, d * xk], [0, 1, 0]])
            a = cv2.warpAffine(g, M, (ws, hs))
            wa = cv2.warpAffine(wt, M, (ws, hs))
            s1 += a * wa
            s2 += a * a * wa
            cnt += wa
        c = np.maximum(cnt, 1e-3)
        cost[i] = cv2.boxFilter(np.maximum(s2 / c - (s1 / c) ** 2, 0), -1, (win, win))
        cover[i] = np.clip(cnt / len(grays) * 255, 0, 255).astype(np.uint8)
    best = cost.argmin(0)
    c0 = np.take_along_axis(cost, best[None], 0)[0]
    cm = np.take_along_axis(cost, np.clip(best - 1, 0, n - 1)[None], 0)[0]
    cp = np.take_along_axis(cost, np.clip(best + 1, 0, n - 1)[None], 0)[0]
    den = cm - 2 * c0 + cp
    off = np.where(den > 1e-6, 0.5 * (cm - cp) / np.maximum(den, 1e-6), 0.0)
    dsub = deltas[best] + np.clip(off, -0.5, 0.5) * (deltas[1] - deltas[0])
    conf = 1 - c0 / (cost.mean(0) + 1e-6)
    textured = local_std(grays[st.center]) >= weak_std
    covered = np.take_along_axis(cover, best[None], 0)[0] > 0.6 * 255
    # hits at either end of the search range do not count: the true depth may lie outside
    inside = (best > 0) & (best < n - 1)
    reliable = textured & covered & inside & (conf > 0.5)
    return (st.f / np.maximum(dsub, 1e-6)).astype(np.float32), conf, reliable, st.f / deltas


def scaled_K(K, scale):
    """st.K is for the view images (st.size); the depth map is scaled by `scale`; pixel-centre aligned intrinsics."""
    Ks = np.asarray(K, np.float64).copy()
    Ks[0, 0] *= scale
    Ks[1, 1] *= scale
    Ks[0, 2], Ks[1, 2] = (K[0, 2] + 0.5) * scale - 0.5, (K[1, 2] + 0.5) * scale - 0.5
    return Ks


def board_check(st, poses, board, depth, rel, scale):
    """Check depth against the background chessboard: PnP gives the board plane (depends only on the square size
    and intrinsics, not on the light field); compute the true depth of every board pixel in the virtual centre camera
    and compare with the light-field estimate. Returns statistics and data for plotting."""
    cand = [int(k) for k in np.argsort(np.abs(st.x_mm)) if poses[k] is not None]
    if not cand:
        return None
    k = cand[0]
    R, t = poses[k]
    # chessboard -> rectified virtual centre camera: X_v = R_bv * X_board + t_bv (also used to register a depth camera)
    R_bv = st.rots[k] @ R
    t_bv = st.rots[k] @ np.asarray(t, np.float64).reshape(3) + np.array([st.x_mm[k], 0.0, 0.0])
    Xv = board["obj"] @ R_bv.T + t_bv
    c = Xv.mean(0)
    nrm = np.linalg.svd(Xv - c)[2][2]
    H, W = depth.shape
    K = scaled_K(st.K, scale)
    uv = (Xv[:, :2] / Xv[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    poly = outer_corner_polygon(uv.reshape(-1, 1, 2).astype(np.float32), board["pattern"])
    mask = np.zeros((H, W), np.uint8)
    pc = poly.mean(0)
    cv2.fillConvexPoly(mask, np.round(pc + (poly - pc) * 0.92).astype(np.int32), 1)     # shrink to avoid board edges
    mask = mask.astype(bool)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    ray_n = ((xx - K[0, 2]) / K[0, 0]) * nrm[0] + ((yy - K[1, 2]) / K[1, 1]) * nrm[1] + nrm[2]
    zt = (nrm @ c) / np.where(np.abs(ray_n) > 1e-9, ray_n, 1e-9)
    T_bv = np.eye(4)
    T_bv[:3, :3], T_bv[:3, 3] = R_bv, t_bv
    sel = mask & rel
    if sel.sum() < 50:
        return {"stats": {"board_depth_mm": float(np.median(Xv[:, 2])), "coverage": float(sel.sum() / max(mask.sum(), 1))},
                "mask": mask, "zt": zt, "poly": poly, "T_bv": T_bv}
    err = depth[sel] - zt[sel]
    rel_err = np.abs(err) / zt[sel]
    stats = {"board_depth_mm": float(np.median(Xv[:, 2])), "coverage": float(sel.sum() / mask.sum()),
             "median_abs_err_pct": float(np.median(rel_err) * 100), "p90_abs_err_pct": float(np.percentile(rel_err, 90) * 100),
             "bias_mm": float(np.median(err)), "rms_mm": float(np.sqrt(np.mean(err ** 2)))}
    return {"stats": stats, "mask": mask, "zt": zt, "poly": poly, "err": err, "T_bv": T_bv}


def _depth_colors(depth, reliable, z_lo, z_hi):
    inv = (1 / depth - 1 / z_hi) / (1 / z_lo - 1 / z_hi)     # colour by 1/Z: more levels for near things
    vis = cv2.applyColorMap((np.clip(inv, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~reliable] = (60, 60, 60)
    return vis


def _colorbar(height, z_lo, z_hi, width=150):
    from PIL import Image, ImageDraw
    bar = np.full((height, width, 3), 30, np.uint8)
    ramp = cv2.applyColorMap(np.linspace(255, 0, height).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)
    bar[:, 12:42] = ramp
    im = Image.fromarray(cv2.cvtColor(bar, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    fs = max(14, height // 30)
    for frac in np.linspace(0, 1, 6):
        z = 1 / (1 / z_lo - frac * (1 / z_lo - 1 / z_hi))
        y = int(np.clip(frac * (height - 1) - fs / 2, 2, height - fs - 4))
        dr.text((50, y), f"{z:.0f} mm", font=_font(fs), fill=(255, 255, 255))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _timeline(path, snap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    shots = [sh for sh in snap["shots"] if sh.get("s_mm") is not None]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    styles = {"accept": ("o", "#2e7d32", "accepted"), "reject": ("x", "#c62828", "retake"),
              "unplanned": ("s", "#9e9e9e", "unplanned")}
    for dec, (mk, col, name) in styles.items():
        pts = [(sh["id"], sh["s_mm"]) for sh in shots if sh.get("decision_orig", sh.get("decision")) == dec]
        if pts:
            a1.plot(*zip(*pts), mk, color=col, label=name, ms=7)
    tg = [(sh["id"], sh["target_mm"]) for sh in shots if sh.get("target_mm") is not None and not snap.get("no_targets")]
    if tg:
        a1.plot(*zip(*tg), "_", color="#555555", ms=14, mew=2, label="target")
    er = [(sh["id"], sh["pos_err_mm"], sh.get("tol_mm")) for sh in shots
          if sh.get("pos_err_mm") is not None and not snap.get("no_targets")]
    if er:
        ids, e, tol = zip(*er)
        a2.bar(ids, e, color=["#c62828" if t is not None and abs(v) > t else "#2e7d32" for v, t in zip(e, tol)])
        tt = [(i, t) for i, t in zip(ids, tol) if t is not None]
        if tt:
            a2.plot(*zip(*tt), "--", color="#f9a825", lw=1, label="tolerance")
            a2.plot([i for i, _ in tt], [-t for _, t in tt], "--", color="#f9a825", lw=1)
            a2.legend(loc="upper right", fontsize=8)
        a2.axhline(0, color="#888888", lw=0.8)
        a2.set_ylabel("position error (mm)")
    else:
        a2.plot([sh["id"] for sh in shots], [sh.get("cam_rot_deg") or 0 for sh in shots], ".-", color="#1565c0")
        a2.set_ylabel("camera rotation (deg, vs previous photo)")
    for b in snap["board_moves"]:
        for ax in (a1, a2):
            ax.axvline(b["shot"], color="#ef6c00", ls="--", lw=1.2)
        a1.annotate(f"board moved {b['deg']:.2f} deg\nre-anchored from scene", (b["shot"], a1.get_ylim()[1]),
                    xytext=(4, -28), textcoords="offset points", fontsize=8, color="#ef6c00")
    a1.set_ylabel("rail position s (mm)")
    if snap.get("no_targets"):     # re-analysis: verdicts are from the original run, positions are recomputed
        a1.set_title(f"Capture (original verdicts, positions from the current algorithm; scout {snap['pitch_scout']:.3f} mm/turn)")
    else:
        a1.set_title(f"Closed-loop capture ({snap['pitch']:.3f} mm/turn; scout measured {snap['pitch_scout']:.3f})")
    a1.grid(alpha=0.3)
    a1.legend(loc="best", fontsize=8, framealpha=0.9)
    a2.set_xlabel("photo number (capture order)")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _depth_check_figure(path, chk, depth, rel, z_near, z_far):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    st_ = chk["stats"]
    poly = chk["poly"]
    x0, y0 = np.floor(poly.min(0)).astype(int) - 15
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 15
    H, W = depth.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    vis = cv2.cvtColor(_depth_colors(depth, rel, z_near, z_far), cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
    a1.imshow(vis)
    p = np.vstack([poly, poly[:1]]) - [x0, y0]
    a1.plot(p[:, 0], p[:, 1], "w--", lw=1)
    a1.set_title(f"Depth on the chessboard (PnP board distance {st_['board_depth_mm']:.0f} mm)")
    a1.axis("off")
    e = chk["err"]
    lim = max(np.percentile(np.abs(e), 98), 1.0)
    a2.hist(np.clip(e, -lim, lim), bins=60, color="#1565c0")
    a2.axvline(0, color="k", lw=0.8)
    a2.set_xlabel("light-field depth - PnP plane depth (mm)")
    a2.set_ylabel("pixels")
    a2.set_title(f"median error {st_['median_abs_err_pct']:.2f}%, 90th percentile {st_['p90_abs_err_pct']:.2f}%, "
                 f"bias {st_['bias_mm']:+.1f} mm")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _drop_flying(depth, rel, frac=0.03):
    """At depth edges (foreground outlines) a pixel's depth often falls between the two layers, which shows up as a
    ring of "flying points" in the point cloud. Pixels whose 3x3 neighbourhood spans more than frac are left out."""
    mx = cv2.dilate(np.where(rel, depth, 0).astype(np.float32), np.ones((3, 3), np.uint8))
    mn = cv2.erode(np.where(rel, depth, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
    return rel & ((mx - mn) <= frac * depth)


def _best_focus_ratio(stack_imgs, single, box, n=4):
    """Split the ROI into n x n tiles; for each tile take the sharpest frame of the focus sweep and compare with the
    single photo; return the median over tiles. An object with depth can only be in focus one layer at a time, so
    comparing "the whole ROI at one focus distance" understates refocusing."""
    x0, y0, x1, y1 = box
    g1 = cv2.cvtColor(single, cv2.COLOR_BGR2GRAY)
    gs = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in stack_imgs]
    xs, ys = np.linspace(x0, x1, n + 1).astype(int), np.linspace(y0, y1, n + 1).astype(int)
    ratios = []
    for i in range(n):
        for j in range(n):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            ref = tenengrad(g1[sl])
            if ref > 20:          # tiles without texture do not count
                ratios.append(max(tenengrad(g[sl]) for g in gs) / ref)
    return float(np.median(ratios)) if ratios else None


def _write_ply(path, st, depth, reliable, color, scale, crop, max_pts=250000):
    """Rectified virtual centre camera frame (mm): x along the rail, z forward."""
    reliable = _drop_flying(depth, reliable)
    ys, xs = np.nonzero(reliable)
    x0, y0, x1, y1 = crop
    ok = (xs / scale >= x0) & (xs / scale < x1) & (ys / scale >= y0) & (ys / scale < y1)
    ys, xs = ys[ok], xs[ok]
    if len(xs) > max_pts:
        keep = np.random.default_rng(0).choice(len(xs), max_pts, replace=False)
        ys, xs = ys[keep], xs[keep]
    Z = depth[ys, xs].astype(np.float64)
    u, v = (xs + 0.5) / scale - 0.5, (ys + 0.5) / scale - 0.5
    K = st.K
    X, Y = (u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1]
    rgb = color[np.clip(np.round(v).astype(int), 0, color.shape[0] - 1),
                np.clip(np.round(u).astype(int), 0, color.shape[1] - 1)][:, ::-1]
    with open(path, "w", encoding="ascii") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(Z)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p in zip(X, Y, Z, *rgb.T):
            f.write(f"{p[0]:.2f} {p[1]:.2f} {p[2]:.2f} {p[3]} {p[4]} {p[5]}\n")
    return len(Z)


# ------------------------------------------------------------------ export
def export(snap, out_dir, long_side=1000, progress=print):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    v = snap["views"]
    st = LightFieldStack([x[1] for x in v], [x[0] for x in v], [x[2] for x in v], snap["K"], snap["dist"],
                         snap["R0"], snap["u0"], long_side)
    vd = snap["views_depth"]
    same = len(vd) == len(v) and all(a[1] is b[1] for a, b in zip(vd, v))     # without projector: same photos
    sd = st if same else LightFieldStack([x[1] for x in vd], [x[0] for x in vd], [x[2] for x in vd], snap["K"],
                                         snap["dist"], snap["R0"], snap["u0"], long_side)
    crop = valid_crop(st)
    cx0, cy0, cx1, cy1 = crop

    def cut(img):
        return img[cy0:cy1, cx0:cx1]

    center = st.views[st.center]
    g = _gain(cut(center))
    span = float(st.x_mm.max() - st.x_mm.min())
    files = {}

    # depth search range comes from the scout; 250-4000 mm without it
    if snap["z_range"]:
        z_lo, z_hi = 0.6 * snap["z_range"][0], min(6.0 * snap["z_range"][1], 8000)
    else:
        z_lo, z_hi = 250.0, 4000.0
    progress("Computing depth...")
    sc = 0.5
    depth, conf, rel, _ = depth_volume(sd, z_lo, z_hi, scale=sc, weak_std=snap["weak_tex_std"])
    zr = depth[rel]
    if zr.size > 100:
        z_near, z_far = (float(v_) for v_ in np.percentile(zr, [3, 97]))
    else:
        z_near, z_far = z_lo, z_hi
    roi = snap["roi"]
    if roi:
        rx0, ry0, rx1, ry1 = roi_box(roi, (depth.shape[1], depth.shape[0]))
        zroi = depth[ry0:ry1, rx0:rx1][rel[ry0:ry1, rx0:rx1]]
    else:
        zroi = zr
    z_obj = float(np.median(zroi)) if zroi.size > 50 else z_near
    z_bg = float(np.percentile(zr, 90)) if zr.size > 100 else z_far

    # 0. Depth accuracy with the background chessboard as ground truth. Projector-on photos often miss the board
    #    (dots on it); the projector-off photo at the same position has the same pose
    poses_d = list(snap.get("poses_depth") or [None] * len(vd))
    for i, (s_d, *_) in enumerate(vd):
        if poses_d[i] is None:
            for (s_r, *_), p in zip(v, snap.get("poses") or []):
                if p is not None and abs(s_r - s_d) < 0.05:
                    poses_d[i] = p
                    break
    chk = board_check(sd, poses_d, snap["board"], depth, rel, sc) if snap.get("board") else None
    if chk and "err" in chk:
        try:
            _depth_check_figure(os.path.join(out_dir, "depth_check.png"), chk, depth, rel, z_near, z_far)
            files["depth_check.png"] = None
        except Exception as e:
            progress(f"depth_check.png not exported: {e}")
        s_ = chk["stats"]
        progress(f"Depth check (chessboard at {s_['board_depth_mm']:.0f} mm): median error {s_['median_abs_err_pct']:.2f}%, "
                 f"bias {s_['bias_mm']:+.1f} mm")

    # depth data: for comparing with a depth camera (realsense_ref.py compare) or your own post-processing
    np.savez_compressed(os.path.join(out_dir, "depth.npz"), depth=depth, reliable=rel, K=scaled_K(sd.K, sc),
                        T_board_to_view=chk["T_bv"] if chk else np.full((4, 4), np.nan),
                        board_obj=snap["board"]["obj"] if snap.get("board") else np.zeros((0, 3)),
                        board_pattern=np.array(snap["board"]["pattern"] if snap.get("board") else (0, 0)),
                        roi_box=np.array(roi_box(snap["roi"], (depth.shape[1], depth.shape[0])) if snap["roi"]
                                         else (0, 0, depth.shape[1], depth.shape[0])),
                        color=cv2.resize(sd.views[sd.center], (depth.shape[1], depth.shape[0]),
                                         interpolation=cv2.INTER_AREA))
    files["depth.npz"] = None

    # 1. Focus sweep: uniform in 1/Z, near -> far -> near
    progress("Focus sweep animation...")
    frames, plain = [], []
    zs = 1 / np.linspace(1 / (0.9 * z_near), 1 / (1.1 * z_far), 36)
    for z in zs:
        img = _bright(cut(st.refocus(st.f / z)), g)
        plain.append(img)
        frames.append(label(img, f"Synthetic-aperture refocus   focus at {z:.0f} mm",
                            f"{len(st.views)} views, rail baseline {span:.1f} mm"))
    # static focal stack (a report cannot show animations): 6 focus distances from near to far
    picks = np.linspace(0, len(frames) - 1, 6).round().astype(int)
    tiles6 = [cv2.resize(frames[i], (frames[i].shape[1] // 2, frames[i].shape[0] // 2), interpolation=cv2.INTER_AREA)
              for i in picks]
    imwrite_unicode(os.path.join(out_dir, "focal_stack.png"),
                    np.vstack([np.hstack(tiles6[:3]), np.hstack(tiles6[3:])]))
    files["focal_stack.png"] = None
    frames = frames + frames[-2:0:-1]
    files["refocus_sweep.gif"] = _write_gif(os.path.join(out_dir, "refocus_sweep.gif"), frames, 640, 0.08)
    try:
        _write_mp4(os.path.join(out_dir, "refocus_sweep.mp4"), frames + frames, 15)
        files["refocus_sweep.mp4"] = None
    except Exception as e:                       # without imageio-ffmpeg only the GIF is written
        progress(f"MP4 not exported: {e}")

    # 2. Parallax animation: rectified views (orientation aligned, only the shift along the rail remains)
    progress("Parallax animation...")
    order = np.argsort(st.x_mm)
    wig = [label(_bright(cut(st.views[k]), g), f"View {n + 1} / {len(order)}   camera at {st.x_mm[k]:+.1f} mm",
                 "near objects move more than far ones - that is parallax")
           for n, k in enumerate(order)]
    wig = wig + wig[-2:0:-1]
    _write_gif(os.path.join(out_dir, "parallax.gif"), wig, 640, 0.12)
    files["parallax.gif"] = None

    # 3. Depth map + colour bar
    dvis = _depth_colors(depth, rel, z_near, z_far)
    dfull = cv2.resize(dvis, st.size, interpolation=cv2.INTER_NEAREST)
    dcut = cut(dfull)
    depth_img = np.hstack([dcut, _colorbar(dcut.shape[0], z_near, z_far)])
    imwrite_unicode(os.path.join(out_dir, "depth.png"), label(depth_img, "Depth (from consistency across views)",
                                                              "grey = no texture or unreliable"))
    files["depth.png"] = None

    # 4. Four-panel figure
    single = _bright(cut(center), g)
    near_img = _bright(cut(st.refocus(st.f / z_obj)), g)
    far_img = _bright(cut(st.refocus(st.f / z_bg)), g)
    if roi:
        x0, y0, x1, y1 = roi_box(roi, st.size)
        box = (max(x0 - cx0, 0), max(y0 - cy0, 0), min(x1 - cx0, cx1 - cx0), min(y1 - cy0, cy1 - cy0))
        sh = lambda im: tenengrad(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[box[1]:box[3], box[0]:box[2]])
        ratio = sh(near_img) / max(sh(single), 1e-6)
        best_ratio = _best_focus_ratio(plain, single, box)
    else:
        ratio = best_ratio = None
    tiles = [label(single, "Single photo (small aperture, nearly all sharp)"),
             label(near_img, f"Refocused on the object, {z_obj:.0f} mm", "background blurred"),
             label(far_img, f"Refocused on the background, {z_bg:.0f} mm", "foreground blurred"),
             label(cv2.resize(dcut, (single.shape[1], single.shape[0]), interpolation=cv2.INTER_NEAREST),
                   f"Depth {z_near:.0f}-{z_far:.0f} mm", "warm = near, cool = far")]
    panel = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    imwrite_unicode(os.path.join(out_dir, "panel.png"), panel)
    files["panel.png"] = None

    # 5. EPI: the pixel row through the middle of the ROI, stacked by camera position from top to bottom
    row = int(((roi[1] + roi[3]) / 2 if roi else 0.5) * st.size[1])
    row = int(np.clip(row, cy0, cy1 - 1))
    rows_h = max(4, min(16, 480 // len(order)))
    epi = np.vstack([np.repeat(st.views[k][row:row + 1, cx0:cx1], rows_h, 0) for k in order])
    guide = single.copy()
    cv2.line(guide, (0, row - cy0), (guide.shape[1], row - cy0), (0, 255, 255), 2)
    imwrite_unicode(os.path.join(out_dir, "epi.png"),
                    np.vstack([label(guide, "this row (yellow line)"),
                               label(_bright(epi, g), "this row in every view (top -> bottom = one rail end -> the other)",
                                     "steeper lines = nearer objects")]))
    files["epi.png"] = None

    # 6. Capture timeline
    try:
        _timeline(os.path.join(out_dir, "timeline.png"), snap)
        files["timeline.png"] = None
    except Exception as e:
        progress(f"timeline.png not exported: {e}")

    # 7. Point cloud
    n_pts = _write_ply(os.path.join(out_dir, "pointcloud.ply"), sd, depth, rel, sd.views[sd.center], sc, crop)
    files["pointcloud.ply"] = None

    summary = {"views": len(st.views), "span_mm": span, "pitch_mm_per_turn": snap["pitch"],
               "pitch_scout": snap["pitch_scout"], "baseline_mm": snap["baseline"],
               "board_moves": [{k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in b.items()}
                               for b in snap["board_moves"]],
               "depth_range_mm": [z_near, z_far], "roi_depth_mm": z_obj, "background_depth_mm": z_bg,
               "roi_refocus_sharpness_vs_single": ratio, "roi_best_focus_sharpness_vs_single": best_ratio,
               "reliable_frac": float(rel.mean()),
               "roi_reliable_frac": float(rel[ry0:ry1, rx0:rx1].mean()) if roi else None,
               "board_depth_check": chk["stats"] if chk else None,
               "depth_views": len(sd.views), "projector": snap.get("projector", False), "points": n_pts,
               "seconds": round(time.time() - t0, 1), "files": sorted(files)}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    progress(f"Export finished: {out_dir} ({summary['seconds']} s)")
    return {"folder": out_dir, "summary": summary}


# ------------------------------------------------------------------ command line: export a folder
def _find(folder, shot):
    """按整理后的目录找一张已拍摄的照片。

    data 里的实拍不再是「一组目录 / 一个时间戳子文件夹 / 一张 CR3」。
    JPG 已删除，CR3 直接放在该组目录下，例如
    data/real time A (耳机)/2026_11_03_0030.CR3。
    session.json 里的 path 多半还是旧的绝对路径，指向已经删掉的时间戳子文件夹；
    那个路径失效后不能当成文件还在。因此先用日志里的文件名，到采集目录本层去找。
    本层没有时，再相信仍然存在的 path，最后才按文件名递归搜索，以便还能读到
    尚未整理、或 EOS Utility 新拍进子文件夹的照片。
    """
    name = shot.get("file") or ""
    if name:
        direct = os.path.join(folder, name)
        if os.path.isfile(direct):
            return direct
    p = shot.get("path", "")
    if p and os.path.isfile(p):
        return p
    if not name:
        return None
    for q in list_images(folder, recursive=True):
        if os.path.basename(q).lower() == name.lower():
            return q
    return None


def reanalyze(folder, out=None, progress=print, workers=4):
    """Run the session again over a set of photos in capture order with the current algorithm, to get an accurate
    position and orientation for every photo. Only the "was the crank right" position checks are relaxed (the photos
    are already taken); sharpness, brightness and chessboard checks on the photos themselves stay.
    The old log is untouched; the re-analysis session log is written inside the export folder."""
    with open(os.path.join(folder, LOG_DIRNAME, "session.json"), "r", encoding="utf-8") as f:
        old = json.load(f)
    cfg = load_settings()
    for k in ("board_cols", "board_rows", "square_mm", "scout_turns", "mm_per_turn", "photo_format",
              "intrinsics_path", "projector", "scout_dir_name"):
        if k in old["settings"]:
            cfg[k] = old["settings"][k]
    cfg.update(plan_mode="fixed", fixed_step_turns=1, pos_tol_mm=1e6, pos_tol_frac=1.0, pos_tol_max_turns=1e6,
               learn_pitch=False)
    intr = Intrinsics.load(resolve_path(cfg["intrinsics_path"]))
    shots = [sh for sh in sorted(old["shots"], key=lambda s: s["id"]) if sh.get("decision") != "void"]
    paths = [(_find(folder, sh), sh) for sh in shots]
    paths = [(p, sh) for p, sh in paths if p]
    progress(f"Re-measuring {len(paths)} photos...")
    with ThreadPoolExecutor(workers) as ex:
        ms = list(ex.map(lambda ps: measure_photo(ps[0], intr, cfg), paths))
    out = out or os.path.join(folder, LOG_DIRNAME, "export_" + time.strftime("%Y%m%d_%H%M%S"))
    S = CaptureSession(os.path.join(out, "reanalysis"), cfg, intr)

    def run(actions):
        for a in actions:
            if a == "need_plan":
                run(S.apply_planning(S.planning_job()()))
                if S.chain:          # photos were taken following old instructions; never close the chain, use every photo
                    S.chain.update(end=-1e9, end_is_scout=False)
            elif a == "need_review":
                run(S.apply_review(S.review_job(allow_extra=False)()))
            elif a == "need_decide":
                run(S.apply_decision(S.decide_job()()))

    for i, (m, (_, sh_old)) in enumerate(zip(ms, paths)):
        acts = S.handle(m)
        S.shots[-1]["decision_orig"] = sh_old.get("decision")
        if i == 0 and old.get("roi"):
            acts += S.set_roi(tuple(old["roi"]))
        run(acts)
    n = sum(1 for sh in S.shots if sh.get("decision") == "accept")
    progress(f"Re-analysis: {n} usable photos; scout {S.pitch_samples[0]:.4f} mm/turn"
             + (f"; chessboard moved {len(S.board_moves)} times (photo " + ", ".join(str(b['shot']) for b in S.board_moves)
                + "), re-anchored from the scene" if S.board_moves else ""))
    snap = snapshot(S)
    snap["no_targets"] = True
    snap["session"] = S
    return snap, out


def main():
    ap = argparse.ArgumentParser(description="Export light-field capture results")
    ap.add_argument("--folder", required=True, help="capture folder (containing _lf_log/session.json)")
    ap.add_argument("--reanalyze", action="store_true", help="re-analyse the whole set with the current algorithm first")
    ap.add_argument("--long", type=int, default=1000, help="long side of the output images in pixels")
    args = ap.parse_args()
    folder = os.path.abspath(args.folder)
    if args.reanalyze:
        snap, out = reanalyze(folder)
    else:
        snap, out = _snapshot_from_log(folder)
    res = export(snap, out, args.long)
    for k, val in res["summary"].items():
        if k != "files":
            print(f"  {k}: {val}")


def _snapshot_from_log(folder):
    """Without re-analysis: use the positions and orientations stored in session.json (only newer logs have them)."""
    with open(os.path.join(folder, LOG_DIRNAME, "session.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    if d.get("version", 1) < 2:
        raise SystemExit("This log was written by an older version (positions may be off and orientations are "
                         "missing); add --reanalyze")
    cfg = dict(load_settings(), **d["settings"])
    intr = Intrinsics.load(resolve_path(cfg["intrinsics_path"]))
    shots = {sh["file"]: sh for sh in d["shots"]}
    views, views_on = [], []
    for v in d["views"]:
        if v["s_mm"] is None or v.get("R_anchor") is None:
            continue
        m = measure_photo(_find(folder, shots[v["file"]]), intr, dict(cfg, scene_check=False))
        if m.ok:
            (views_on if v["slot"] == "on" else views).append((v["s_mm"], m.preview, np.array(v["R_anchor"]), m))
    views.sort(key=lambda x: x[0])
    views_on.sort(key=lambda x: x[0])
    vd = views_on if len(views_on) >= 3 else views
    rail, anchor = d["rail"], d["anchor"]
    R0 = np.array(anchor["R_cam0"])
    m0 = views[0][3]
    sc = d.get("scout") or {}
    snap = {"views": [x[:3] for x in views], "views_depth": [x[:3] for x in vd],
            "poses": [_pose(x[3]) for x in views], "poses_depth": [_pose(x[3]) for x in vd], "board": _board_info(cfg),
            "K": m0.preview_K, "dist": m0.dist, "R0": R0,
            "u0": R0 @ np.array(rail["u_board"]), "roi": d["roi"],
            "z_range": (sc["z_near"], sc["z_far"]) if sc.get("reliable") else None, "shots": d["shots"],
            "pitch": d["pitch_mm_per_turn"], "pitch_scout": (d.get("pitch_samples") or [d["pitch_mm_per_turn"]])[0],
            "board_moves": d.get("board_moves", []), "baseline": rail["baseline_mm"],
            "weak_tex_std": cfg["weak_tex_std"], "projector": bool(cfg.get("projector")), "folder": folder}
    return snap, os.path.join(folder, LOG_DIRNAME, "export_" + time.strftime("%Y%m%d_%H%M%S"))


if __name__ == "__main__":
    main()
