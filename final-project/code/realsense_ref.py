# -*- coding: utf-8 -*-
"""
Light field vs depth camera (Intel RealSense D4xx): take one reference depth map and compare it pixel by pixel with
the depth exported from the light field.
Independent of the capture GUI; run on its own (like the calibration program).

  First time only, install the SDK's Python package (needs internet):  pip install pyrealsense2
  1. After the light-field set is captured and exported, leave the scene and the chessboard alone and take the
     reference depth with the RealSense:
       python realsense_ref.py capture --out "../data/S3_run1/realsense"
  2. Compare:
       python realsense_ref.py compare --rs "../data/S3_run1/realsense" --lf "../data/S3_run1/_lf_log/export_20261105_101010"

How the two cameras are aligned: both see the same background chessboard. The light-field export already stores the
transform "chessboard -> light-field virtual centre camera" (depth.npz in the export folder); finding the chessboard
again in the RealSense colour image and solving PnP gives "chessboard -> RealSense".
Chaining the two puts every RealSense depth point into the light-field frame, where it is projected onto the same
pixel of the light-field depth map and compared. No manual registration is needed.

Output (in compare_<export name>/ inside the --rs folder):
  compare.png        light-field depth / RealSense depth (seen from the light field) / difference / error histogram
  stats.json         median error, share within 1% / 2% / 5%, valid-depth share of each method in the ROI,
                     error of the RealSense itself on the chessboard
  realsense_in_lf.ply  RealSense point cloud in the same frame as the light-field pointcloud.ply: open both in
                       MeshLab and they are already overlaid
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from lf_common import find_board, imread_unicode, imwrite_unicode


# ------------------------------------------------------------------ 1. Reference depth
def capture(out, frames=30, warmup=45, size=(1280, 720), fps=30):
    """Median of `frames` frames (per pixel, ignoring 0 = no measurement); much cleaner than one frame.
    Depth is aligned to the colour camera: one colour image + one depth map (mm) of the same size, pixel by pixel."""
    try:
        import pyrealsense2 as rs
    except ImportError:
        sys.exit("pyrealsense2 is not installed: run  pip install pyrealsense2  while online")
    os.makedirs(out, exist_ok=True)
    pipe, cfg = rs.pipeline(), rs.config()
    w, h = size
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    try:
        prof = pipe.start(cfg)
    except RuntimeError as e:
        # some models / USB 2.0 ports cannot do 1280x720 depth; step down
        print(f"{w}x{h} failed ({e}), using 848x480")
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, fps)
        prof = pipe.start(cfg)
    dev = prof.get_device()
    ds = dev.first_depth_sensor()
    try:            # "High Accuracy" preset: more holes, but what is measured is more accurate - good for a reference
        ds.set_option(rs.option.visual_preset, int(rs.rs400_visual_preset.high_accuracy))
    except Exception:
        pass
    scale = ds.get_depth_scale()
    align = rs.align(rs.stream.color)
    print(f"Camera: {dev.get_info(rs.camera_info.name)} (serial {dev.get_info(rs.camera_info.serial_number)}), "
          f"warming up {warmup} frames...")
    try:
        for _ in range(warmup):
            pipe.wait_for_frames()
        depths, color, intr = [], None, None
        for i in range(frames):
            fs = align.process(pipe.wait_for_frames())
            d, c = fs.get_depth_frame(), fs.get_color_frame()
            if not d or not c:
                continue
            depths.append(np.asanyarray(d.get_data()).astype(np.float32) * scale * 1000.0)
            color = np.asanyarray(c.get_data()).copy()
            intr = c.profile.as_video_stream_profile().intrinsics
            print(f"\r  frame {i + 1}/{frames}", end="")
        print()
    finally:
        pipe.stop()
    stack = np.stack(depths)
    stack[stack <= 0] = np.nan
    with np.errstate(all="ignore"):
        depth = np.nanmedian(stack, 0)
        spread = np.nanstd(stack, 0)
    depth = np.nan_to_num(depth, nan=0.0).astype(np.float32)
    np.save(os.path.join(out, "depth_mm.npy"), depth)
    imwrite_unicode(os.path.join(out, "color.png"), color)
    meta = {"fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy, "coeffs": list(intr.coeffs),
            "model": str(intr.model), "width": intr.width, "height": intr.height,
            "device": dev.get_info(rs.camera_info.name), "serial": dev.get_info(rs.camera_info.serial_number),
            "frames": len(depths), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "valid_frac": float((depth > 0).mean()), "median_frame_std_mm": float(np.nanmedian(spread))}
    with open(os.path.join(out, "intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    v = depth[depth > 0]
    lo, hi = (np.percentile(v, [2, 98]) if v.size else (300, 3000))
    vis = cv2.applyColorMap((np.clip((1 / np.maximum(depth, 1) - 1 / hi) / (1 / lo - 1 / hi), 0, 1) * 255)
                            .astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[depth <= 0] = 40
    imwrite_unicode(os.path.join(out, "depth_preview.png"), np.hstack([color, vis]))
    print(f"Saved to {out}: valid depth {meta['valid_frac'] * 100:.0f}%, "
          f"median frame-to-frame spread {meta['median_frame_std_mm']:.1f} mm")
    return meta


# ------------------------------------------------------------------ 2. Compare with the light field
def _rs_K(meta):
    K = np.array([[meta["fx"], 0, meta["ppx"]], [0, meta["fy"], meta["ppy"]], [0, 0, 1]], np.float64)
    # RealSense colour cameras mostly use "Inverse Brown Conrady" with coefficients near 0; approximate with OpenCV
    dist = np.array((meta.get("coeffs") or [0, 0, 0, 0, 0])[:5], np.float64)
    return K, dist


def rs_board_pose(color, meta, pattern, obj):
    """Chessboard in the RealSense colour image -> (R, t): X_rs = R * X_board + t."""
    K, dist = _rs_K(meta)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    corners = find_board(gray, tuple(int(v) for v in pattern), 1600)
    if corners is None:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj.astype(np.float64), rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj - corners) ** 2, axis=2))))
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3), corners, err


def rs_points(depth, meta):
    """Depth map -> 3D points (mm) in the RealSense colour camera frame, plus their pixels."""
    K, dist = _rs_K(meta)
    ys, xs = np.nonzero(depth > 0)
    pts = np.stack([xs, ys], 1).astype(np.float64).reshape(-1, 1, 2)
    xn = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    Z = depth[ys, xs].astype(np.float64)
    return np.column_stack([xn[:, 0] * Z, xn[:, 1] * Z, Z]), ys, xs


def compare(rs_dir, lf_dir, out=None):
    lf = np.load(os.path.join(lf_dir, "depth.npz"))
    D, rel, K = lf["depth"], lf["reliable"], lf["K"]
    T_bv = lf["T_board_to_view"]
    if not np.isfinite(T_bv).all():
        sys.exit("This light-field export has no chessboard pose (board not detected); cannot align the depth camera")
    obj, pattern = lf["board_obj"], tuple(int(v) for v in lf["board_pattern"])
    x0, y0, x1, y1 = (int(v) for v in lf["roi_box"])
    with open(os.path.join(rs_dir, "intrinsics.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    color = imread_unicode(os.path.join(rs_dir, "color.png"))
    depth_rs = np.load(os.path.join(rs_dir, "depth_mm.npy"))
    pose = rs_board_pose(color, meta, pattern, obj)
    if pose is None:
        sys.exit("No chessboard found in the RealSense colour image: the whole board must be visible to the RealSense, "
                 f"with the same inner-corner count as the light-field set ({pattern[0]}x{pattern[1]})")
    R_br, t_br, corners, reproj = pose
    out = out or os.path.join(rs_dir, "compare_" + os.path.basename(os.path.normpath(lf_dir)))
    os.makedirs(out, exist_ok=True)

    # RealSense points -> chessboard coordinates -> light-field virtual centre camera
    P, ys, xs = rs_points(depth_rs, meta)
    Xb = (P - t_br) @ R_br                            # X_board = Rᵀ(X_rs − t)
    Xv = Xb @ T_bv[:3, :3].T + T_bv[:3, 3]
    front = Xv[:, 2] > 1.0
    Xv, ys, xs = Xv[front], ys[front], xs[front]
    H, W = D.shape
    u = np.round(K[0, 0] * Xv[:, 0] / Xv[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Xv[:, 1] / Xv[:, 2] + K[1, 2]).astype(int)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    Zr = np.full(H * W, np.inf)
    np.minimum.at(Zr, v[inside] * W + u[inside], Xv[inside, 2])      # nearest point per pixel (occluded points drop)
    Zr = Zr.reshape(H, W)
    rs_ok = np.isfinite(Zr)
    Zr[~rs_ok] = 0

    both = rel & rs_ok
    err = np.where(both, D - Zr, np.nan)
    rerr = np.abs(err) / np.where(both, Zr, 1)

    def stats_of(mask):
        e, r = err[mask & both], rerr[mask & both]
        if e.size < 50:
            return {"pixels": int(e.size)}
        return {"pixels": int(e.size), "median_abs_err_pct": float(np.median(r) * 100),
                "within_1pct": float((r < 0.01).mean()), "within_2pct": float((r < 0.02).mean()),
                "within_5pct": float((r < 0.05).mean()), "bias_mm": float(np.median(e)),
                "median_abs_err_mm": float(np.median(np.abs(e)))}

    roi = np.zeros_like(rel)
    roi[y0:y1, x0:x1] = True
    # how accurate is the RealSense itself on the chessboard plane (PnP plane as ground truth)
    nb = R_br[:, 2]
    db = nb @ t_br
    on_board = ((np.abs(Xb[:, 0] - obj[:, 0].mean()) < np.ptp(obj[:, 0]) * 0.45)
                & (np.abs(Xb[:, 1] - obj[:, 1].mean()) < np.ptp(obj[:, 1]) * 0.45)
                & (np.abs(Xb[:, 2]) < 30))         # ignore things in front of the board
    Pin = P[on_board]
    rs_board = None
    if len(Pin) > 100:
        z_plane = db / ((Pin / Pin[:, 2:3]) @ nb)          # distance along the ray to the PnP plane (Z)
        e_b = Pin[:, 2] - z_plane
        rs_board = {"points": int(len(Pin)), "median_abs_err_pct": float(np.median(np.abs(e_b) / z_plane) * 100),
                    "bias_mm": float(np.median(e_b))}
    result = {"rs_device": meta.get("device"), "rs_board_reproj_px": reproj,
              "roi": stats_of(roi), "whole_image": stats_of(np.ones_like(rel)),
              "roi_valid_frac_lightfield": float(rel[roi].mean()), "roi_valid_frac_realsense": float(rs_ok[roi].mean()),
              "roi_valid_frac_both": float(both[roi].mean()), "realsense_on_board": rs_board}
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    _figure(os.path.join(out, "compare.png"), lf["color"], D, rel, Zr, rs_ok, err, rerr, both, (x0, y0, x1, y1), result)
    _ply(os.path.join(out, "realsense_in_lf.ply"), Xv[inside], color[ys[inside], xs[inside]])
    r = result["roi"]
    print(f"ROI pixels with depth from both methods: {r.get('pixels', 0)}; " +
          (f"median error {r['median_abs_err_pct']:.2f}% ({r['median_abs_err_mm']:.1f} mm), "
           f"within 2%: {r['within_2pct'] * 100:.0f}%"
           if "median_abs_err_pct" in r else "too few for statistics"))
    print(f"Valid depth in ROI: light field {result['roi_valid_frac_lightfield'] * 100:.0f}%, "
          f"RealSense {result['roi_valid_frac_realsense'] * 100:.0f}%; results in {out}")
    return result


def _figure(path, color, D, rel, Zr, rs_ok, err, rerr, both, box, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    v = np.concatenate([D[rel], Zr[rs_ok]])
    lo, hi = np.percentile(v, [3, 97]) if v.size else (300, 3000)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    x0, y0, x1, y1 = box
    for a, img, ttl in ((ax[0, 0], np.where(rel, D, np.nan), "Light-field depth (mm)"),
                        (ax[0, 1], np.where(rs_ok, Zr, np.nan), "RealSense depth (seen from the light field)")):
        im = a.imshow(img, cmap="turbo_r", vmin=lo, vmax=hi)
        a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="w", ls="--"))
        a.set_title(ttl)
        a.axis("off")
        fig.colorbar(im, ax=a, fraction=0.03)
    im = ax[1, 0].imshow(np.where(both, (err / np.where(both, Zr, 1)) * 100, np.nan), cmap="coolwarm", vmin=-5, vmax=5)
    ax[1, 0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="k", ls="--"))
    ax[1, 0].set_title("Light field - RealSense (%, red = light field farther)")
    ax[1, 0].axis("off")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.03)
    r = rerr[both] * 100
    ax[1, 1].hist(np.clip(r, 0, 10), bins=50, color="#1565c0")
    roi = result["roi"]
    ttl = "Pixels with depth from both methods: relative error"
    if "median_abs_err_pct" in roi:
        ttl += f"\nROI median error {roi['median_abs_err_pct']:.2f}%, within 2%: {roi['within_2pct'] * 100:.0f}%"
    ax[1, 1].set_title(ttl)
    ax[1, 1].set_xlabel("|light field - RealSense| / RealSense (%, values above 10% in the last bin)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _ply(path, X, bgr):
    with open(path, "w", encoding="ascii") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(X, bgr):
            f.write(f"{p[0]:.2f} {p[1]:.2f} {p[2]:.2f} {c[2]} {c[1]} {c[0]}\n")


def main():
    ap = argparse.ArgumentParser(description="Light field vs RealSense depth camera")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="take a reference depth map with the RealSense")
    c.add_argument("--out", required=True, help="output folder, e.g. ../data/S3_run1/realsense")
    c.add_argument("--frames", type=int, default=30, help="number of frames for the median")
    k = sub.add_parser("compare", help="compare with the light-field export")
    k.add_argument("--rs", required=True, help="folder written by capture")
    k.add_argument("--lf", required=True, help="light-field export folder (_lf_log/export_<time>, with depth.npz)")
    args = ap.parse_args()
    if args.cmd == "capture":
        capture(os.path.abspath(args.out), args.frames)
    else:
        compare(os.path.abspath(args.rs), os.path.abspath(args.lf))


if __name__ == "__main__":
    main()
