# -*- coding: utf-8 -*-
"""
Intrinsic calibration of a Canon EOS R50 + RF-S 18-45mm (standalone program, separate from the capture GUI)

Usage (in the iavi environment, from the code folder):
  1) Make a printable chessboard (optional):
       python calibrate_r50.py --make-board A4
  2) Take 20-30 calibration photos into data/calibration data/ (this set is all CR3)
  3) Calibrate:
       python calibrate_r50.py
       # with only CR3 in the folder, RAW is decoded at full size automatically
       # with only JPEG, JPEG is used; with both, --source jpg or --source raw is required

Output in data/calibration/:
  r50_intrinsics_jpg.json / .npz   intrinsics, distortion, per-image error, parameter uncertainty
  calib_report_jpg.png             corner coverage + per-image reprojection error
  undistort_check_jpg.jpg          before / after undistortion

Same procedure as Lab3 calibration.py: find corners -> calibrateCamera -> per-image reprojection error.
Extras: EXIF consistency check, automatic removal of bad images, corner coverage and tilt checks, parameter std.
JPEG and RAW must be calibrated separately: in-camera JPEGs may be distortion-corrected, so the geometry differs.
"""

import argparse
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lf_common import (CALIB_DIR, JPEG_EXTS, R50_SENSOR_W_MM, RAW_EXTS, board_object_points,
                       find_board, imread_unicode, imwrite_unicode, read_exif,
                       read_raw_rgb, save_intrinsics_json)

# Model choice: k1k2p is the default (k3 fixed at 0). k3 is only well estimated when corners cover the image corners;
# otherwise it overfits easily
MODELS = {
    "k1k2": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "k1k2p": cv2.CALIB_FIX_K3,
    "full": 0,
}
CELL_NAMES = ["top left", "top centre", "top right", "middle left", "centre", "middle right", "bottom left",
              "bottom centre", "bottom right"]


# ------------------------------------------------------------------ 1. Printable chessboard
def make_board(paper, square_mm, cols, rows, dpi, out_dir):
    from PIL import Image
    paper_mm = {"A4": (297, 210), "A3": (420, 297)}[paper]       # landscape
    nx, ny = cols + 1, rows + 1                                  # squares = inner corners + 1
    bw, bh = nx * square_mm, ny * square_mm
    if bw > paper_mm[0] - 20 or bh > paper_mm[1] - 20:
        limit = min((paper_mm[0] - 20) / nx, (paper_mm[1] - 20) / ny)
        raise SystemExit(f"{nx}x{ny} squares of {square_mm} mm do not fit on {paper}; largest square {limit:.1f} mm")

    ppm = dpi / 25.4
    W, H = round(paper_mm[0] * ppm), round(paper_mm[1] * ppm)
    img = np.full((H, W), 255, np.uint8)
    ox, oy = (W - bw * ppm) / 2, (H - bh * ppm) / 2
    # round each border separately so the rounding error does not accumulate over the board
    xs = [round(ox + i * square_mm * ppm) for i in range(nx + 1)]
    ys = [round(oy + j * square_mm * ppm) for j in range(ny + 1)]
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                img[ys[j]:ys[j + 1], xs[i]:xs[i + 1]] = 0
    note = f"{cols}x{rows} inner corners, square {square_mm:g} mm. Print at 100% and measure the squares."
    cv2.putText(img, note, (round(ox), ys[-1] + round(6 * ppm)), cv2.FONT_HERSHEY_SIMPLEX,
                dpi / 300 * 1.0, 120, max(1, dpi // 150), cv2.LINE_AA)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"board_{paper}_{cols}x{rows}_{square_mm:g}mm.png")
    Image.fromarray(img).save(path, dpi=(dpi, dpi))
    print(f"Chessboard saved: {path}")
    print("Print at \"actual size / 100%\", glue to a rigid board, then measure 10 squares with calipers and divide by 10.")
    print("Printers often scale by about 1%; enter the measured square size or every millimetre will be off by that.")


# this calibration set is not in data/calibration/R50_18mm but in data/calibration data (with a space), extension .CR3
DEFAULT_IMAGE_DIR = os.path.join(os.path.dirname(CALIB_DIR), "calibration data")


# ------------------------------------------------------------------ 2. Read images and find corners
def collect_images(folder, source):
    """Collect the JPEG or CR3 files of a folder.

    On Windows Canon files are .CR3, not .cr3, so compare in lower case.
    No glob: the project path is non-ASCII and the folder name has a space; listdir is safer and skips sub-folders.
    """
    exts = JPEG_EXTS if source == "jpg" else RAW_EXTS
    if not os.path.isdir(folder):
        return []
    found = []
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in exts:
            found.append(path)
    return sorted(found)


def resolve_source(folder, source):
    """Decide whether to read JPEG or CR3 this time.

    auto: CR3 only -> RAW; JPEG only -> JPEG.
    With both present, do not guess. In-camera JPEGs, and the preview inside a CR3, may be distortion-corrected
    and are not the same pixels as the full-size RAW decode. On the same photo the two corner sets can differ by
    several pixels; mixing them in one calibration skews the distortion coefficients.
    """
    if source != "auto":
        return source
    if not os.path.isdir(folder):
        raise SystemExit(f"Calibration photo folder not found: {folder}")
    raws = collect_images(folder, "raw")
    jpgs = collect_images(folder, "jpg")
    if raws and not jpgs:
        print(f"Folder contains only CR3 ({len(raws)} files); calibrating with full-size RAW decoding.")
        return "raw"
    if jpgs and not raws:
        print(f"Folder contains only JPEG ({len(jpgs)} files); calibrating with JPEG.")
        return "jpg"
    if raws and jpgs:
        raise SystemExit(
            f"{folder} contains both {len(jpgs)} JPEG and {len(raws)} CR3 files.\n"
            "Their geometry may differ; calibrate them separately: --source jpg or --source raw."
        )
    raise SystemExit(f"No JPEG or CR3 found: {folder}")


def read_for_calib(path, source):
    # JPEG is decoded directly. CR3 must use the full-size RAW of read_raw_rgb, not the embedded preview:
    # the preview is brighter and may include in-camera processing, so its corners do not line up with the RAW.
    # read_raw_rgb uses user_flip=0 (no rotation by the orientation tag), so pixels keep the sensor's 6000x4000;
    # otherwise landscape and portrait shots would differ in size and later be dropped.
    return imread_unicode(path) if source == "jpg" else read_raw_rgb(path)


def detect_all(files, source, pattern, square_mm, show=False):
    """Full-size images for calibration: no reduced decoding, because corner accuracy sets intrinsic accuracy."""
    obj = board_object_points(*pattern, square_mm)
    obj_list, img_list, used, size = [], [], [], None
    for path in files:
        name = os.path.basename(path)
        img = read_for_calib(path, source)
        if img is None:
            print(f"  x {name}: cannot be read")
            continue
        h, w = img.shape[:2]
        if size is None:
            size = (w, h)
        elif (w, h) != size:
            print(f"  x {name}: size {w}x{h} differs from the first image {size[0]}x{size[1]}, skipped")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = find_board(gray, pattern, detect_long=2000)
        if corners is None:
            print(f"  x {name}: no {pattern[0]}x{pattern[1]} chessboard found")
            continue
        print(f"  ✓ {name}", flush=True)
        obj_list.append(obj)
        img_list.append(corners)
        used.append(path)
        if show:
            vis = cv2.drawChessboardCorners(img.copy(), pattern, corners, True)
            s = 1200 / max(w, h)
            cv2.imshow("corners", cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
            cv2.waitKey(300)
    if show:
        cv2.destroyAllWindows()
    return obj_list, img_list, used, size


# ------------------------------------------------------------------ 3. Calibration and bad-image removal
def calibrate(obj_list, img_list, size, flags):
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
    rms, K, dist, rvecs, tvecs, std_in, _, per_view = cv2.calibrateCameraExtended(
        obj_list, img_list, size, None, None, flags=flags, criteria=crit)
    return {"rms": float(rms), "K": K, "dist": dist.reshape(-1), "rvecs": rvecs, "tvecs": tvecs,
            "std": std_in.reshape(-1), "per_view": per_view.reshape(-1)}


def calibrate_with_pruning(obj_list, img_list, size, flags, prune):
    """Remove images whose error exceeds `prune` times the median (usually blurred or a board not flat) and
    recalibrate; at most 30% are removed."""
    keep = list(range(len(obj_list)))
    min_keep = max(8, int(np.ceil(0.7 * len(obj_list))))
    while True:
        res = calibrate([obj_list[i] for i in keep], [img_list[i] for i in keep], size, flags)
        if prune <= 0:
            return res, keep
        errs = res["per_view"]
        limit = max(prune * float(np.median(errs)), 0.3)
        worst = int(np.argmax(errs))
        if errs[worst] <= limit or len(keep) - 1 < min_keep:
            return res, keep
        keep.pop(worst)      # one at a time: a bad image biases the intrinsics, which changes the others' errors


# ------------------------------------------------------------------ 4. Result checks
def view_geometry(res):
    # per image: angle between board normal and optical axis (tilt), and board-to-camera distance
    tilt, dist_mm = [], []
    for r, t in zip(res["rvecs"], res["tvecs"]):
        R = cv2.Rodrigues(r)[0]
        tilt.append(float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0, 1)))))
        dist_mm.append(float(np.linalg.norm(t)))
    return tilt, dist_mm


def coverage_cells(img_list, size):
    # split the image into 3x3 cells and count the corners in each
    pts = np.vstack([c.reshape(-1, 2) for c in img_list])
    ix = np.clip((pts[:, 0] / size[0] * 3).astype(int), 0, 2)
    iy = np.clip((pts[:, 1] / size[1] * 3).astype(int), 0, 2)
    return np.bincount(iy * 3 + ix, minlength=9)


def exif_check(files, _source):
    # JPEG: read the file's own EXIF; CR3: read the EXIF of the embedded preview (read_exif handles both).
    # If focal length or aperture changed during the set, it is not one set of intrinsics.
    ex = [read_exif(p) for p in files]
    ex = [e for e in ex if e]
    if not ex:
        print("EXIF: not readable (calibration not affected)")
        return {}
    for key, label in (("focal_mm", "focal length"), ("fnumber", "aperture")):
        vals = sorted({e[key] for e in ex if e.get(key) is not None})
        if len(vals) > 1:
            print(f"! EXIF {label} is not constant: {vals}. These photos are not one set of intrinsics; fix it and reshoot")
    return ex[0]


def report(res, keep, used, img_list, size, tilt, dist_mm, flags_name, exif):
    K, d, s = res["K"], res["dist"], res["std"]
    print(f"\nUsing {len(keep)} / {len(used)} images, model {flags_name}")
    print(f"Reprojection error RMS = {res['rms']:.4f} px")
    print(f"fx = {K[0, 0]:.2f} ± {s[0]:.2f}    fy = {K[1, 1]:.2f} ± {s[1]:.2f}")
    print(f"cx = {K[0, 2]:.2f} ± {s[2]:.2f}    cy = {K[1, 2]:.2f} ± {s[3]:.2f}")
    print(f"k1 = {d[0]:.5f} ± {s[4]:.5f}    k2 = {d[1]:.5f} ± {s[5]:.5f}")
    print(f"p1 = {d[2]:.6f} ± {s[6]:.6f}    p2 = {d[3]:.6f} ± {s[7]:.6f}")
    if len(d) > 4 and d[4] != 0:
        print(f"k3 = {d[4]:.5f} ± {s[8]:.5f}")

    print("\nPer-image reprojection error (largest first):")
    order = np.argsort(-res["per_view"])
    for j in order:
        print(f"  {res['per_view'][j]:.3f} px   tilt {tilt[j]:5.1f} deg   distance {dist_mm[j]:6.0f} mm   "
              f"{os.path.basename(used[keep[j]])}")

    print("\nChecks:")
    focal = exif.get("focal_mm")
    if focal:
        expect = focal * size[0] / R50_SENSOR_W_MM
        print(f"  Focal length: EXIF {focal:g} mm -> expected fx ~ {expect:.0f}, calibrated {K[0, 0]:.0f}"
              f" (off by {(K[0, 0] / expect - 1) * 100:+.1f}%)")
    offset = np.hypot(K[0, 2] - size[0] / 2, K[1, 2] - size[1] / 2) / size[0]
    print(f"  Principal point offset from image centre: {offset * 100:.2f}% (of image width)")
    if offset > 0.03:
        print("  ! The principal point is far off; usually the views are not varied enough - add more photos")
    if res["rms"] > 1.0:
        print("  ! RMS is high: check that the board is flat, the photos are sharp and the focal length did not change")
    cells = coverage_cells([img_list[i] for i in keep], size)
    empty = [CELL_NAMES[i] for i in range(9) if cells[i] == 0]
    if empty:
        print(f"  ! No corners in these image areas: {', '.join(empty)}. Distortion is strongest at the edges; "
              f"add photos with the board near these places")
    else:
        print("  Corner coverage: every cell of the 3x3 grid has corners")
    if max(tilt) < 20:
        print(f"  ! Largest tilt is only {max(tilt):.0f} deg. With the board always facing the camera, focal length and "
              f"distance cannot be separated; add photos tilted by about 30 deg")
    else:
        print(f"  Tilt range {min(tilt):.0f}-{max(tilt):.0f} deg")
    return empty


def save_plots(res, keep, used, img_list, size, source, out_dir):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5))
    kept = set(keep)
    for i, c in enumerate(img_list):
        p = c.reshape(-1, 2)
        if i in kept:
            a.scatter(p[:, 0], p[:, 1], s=2)
        else:
            a.scatter(p[:, 0], p[:, 1], s=4, c="red", marker="x")
    for k in (1, 2):
        a.axvline(size[0] * k / 3, color="gray", lw=0.5)
        a.axhline(size[1] * k / 3, color="gray", lw=0.5)
    a.set(xlim=(0, size[0]), ylim=(size[1], 0), title="Corner coverage (red = excluded)",
          xlabel="x (px)", ylabel="y (px)")
    a.set_aspect("equal")
    names = [os.path.basename(used[i]) for i in keep]
    b.bar(range(len(names)), res["per_view"])
    b.axhline(res["rms"], color="r", ls="--", label=f"RMS {res['rms']:.3f} px")
    b.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    b.set(title="Per-view reprojection error", ylabel="px")
    b.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"calib_report_{source}.png"), dpi=130)
    plt.close(fig)

    img = read_for_calib(used[keep[0]], source)
    und = cv2.undistort(img, res["K"], res["dist"])
    pair = np.hstack([img, und])
    s = 2000 / pair.shape[1]
    imwrite_unicode(os.path.join(out_dir, f"undistort_check_{source}.jpg"),
                    cv2.resize(pair, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


# ------------------------------------------------------------------ 5. Main
def run(args):
    pattern = (args.cols, args.rows)
    files = collect_images(args.images, args.source)
    if not files:
        raise SystemExit(f"No {args.source} photos found: {args.images}")
    print(f"Folder {args.images}: {len(files)} images")
    print(f"Chessboard {args.cols}x{args.rows} inner corners, {args.square} mm squares")
    exif = exif_check(files, args.source)

    obj_list, img_list, used, size = detect_all(files, args.source, pattern, args.square, args.show)
    if len(used) < 6:
        raise SystemExit(f"Only {len(used)} images with a detected chessboard; at least 6 needed (20+ recommended)")

    res, keep = calibrate_with_pruning(obj_list, img_list, size, MODELS[args.model], args.prune)
    excluded = [os.path.basename(used[i]) for i in range(len(used)) if i not in keep]
    if excluded:
        print(f"\nRemoved for large error: {', '.join(excluded)}")
    tilt, dist_mm = view_geometry(res)
    empty = report(res, keep, used, img_list, size, tilt, dist_mm, args.model, exif)

    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"r50_intrinsics_{args.source}")
    std = dict(zip(["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"], res["std"][:9].tolist()))
    save_intrinsics_json(base + ".json", res["K"], res["dist"], size, {
        "camera": exif.get("model") or "Canon EOS R50", "lens": exif.get("lens") or "RF-S 18-45mm",
        "focal_mm_exif": exif.get("focal_mm"), "fnumber_exif": exif.get("fnumber"),
        "source": args.source, "model": args.model, "rms_px": res["rms"], "std": std,
        "n_used": len(keep), "n_total": len(files), "excluded": excluded, "coverage_empty": empty,
        "board": {"cols": args.cols, "rows": args.rows, "square_mm": args.square},
        "per_view": [{"file": os.path.basename(used[i]), "err_px": float(res["per_view"][j]),
                      "tilt_deg": tilt[j], "dist_mm": dist_mm[j]} for j, i in enumerate(keep)],
        "images_dir": args.images, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    np.savez(base + ".npz", intrinsic_matrix=res["K"], distortion=res["dist"], image_size=np.array(size),
             rms=res["rms"], R=np.array(res["rvecs"]), t=np.array(res["tvecs"]))
    save_plots(res, keep, used, img_list, size, args.source, args.out)
    print(f"\nIntrinsics saved: {base}.json")
    return res


def main():
    p = argparse.ArgumentParser(description="Canon R50 intrinsic calibration")
    p.add_argument("--images", default=DEFAULT_IMAGE_DIR, help="folder with the calibration photos")
    p.add_argument("--source", choices=["auto", "jpg", "raw"], default="auto",
                   help="auto: CR3 only -> RAW, JPEG only -> JPEG")
    # the physical calibration board: 11 x 8 inner corners, 20 mm squares.
    # Inner corners are where neighbouring black and white squares meet, not the square count; OpenCV's patternSize
    # is (columns, rows), so cols=11, rows=8, which is 12x9 squares.
    # The defaults live here and do not come from the GUI's lf_settings.json: the background chessboard and this
    # calibration board need not be the same board,
    # and sharing the settings file could pick up the wrong corner counts or size, skewing every millimetre.
    # If the printer scaled the board, measure the real square size with calipers and override this 20 with --square.
    p.add_argument("--cols", type=int, default=11, help="chessboard inner corners per row")
    p.add_argument("--rows", type=int, default=8, help="chessboard inner corners per column")
    p.add_argument("--square", type=float, default=20.0, help="square size in mm (measured with calipers)")
    p.add_argument("--model", choices=list(MODELS), default="k1k2p", help="distortion model")
    p.add_argument("--prune", type=float, default=2.5, help="drop images whose error exceeds this many medians; 0 = keep all")
    p.add_argument("--out", default=CALIB_DIR, help="output folder")
    p.add_argument("--show", action="store_true", help="show the detected corners image by image")
    p.add_argument("--make-board", choices=["A4", "A3"], help="only make a printable chessboard PNG, no calibration")
    p.add_argument("--dpi", type=int, default=300, help="resolution of the chessboard PNG")
    args = p.parse_args()
    if args.make_board:
        make_board(args.make_board, args.square, args.cols, args.rows, args.dpi, args.out)
    else:
        args.source = resolve_source(args.images, args.source)
        run(args)


if __name__ == "__main__":
    main()
