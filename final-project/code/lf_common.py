# -*- coding: utf-8 -*-
"""
Light-field closed-loop capture - shared module

calibrate_r50.py (camera calibration) and lf_capture_gui.py (online capture GUI) both use:
  1. the settings file lf_settings.json
  2. image reading: non-ASCII paths, reduced JPEG decoding, CR3 embedded previews, ignoring EXIF orientation
  3. chessboard: detection, sub-pixel refinement, fixed corner order
  4. intrinsics: save / load / rescale to a resolution / estimate when uncalibrated
  5. folder watching: wait until files are fully written, pair the CR3 and JPG of one shot
Calibration and capture share the same corner detection and ordering, so "corner i" is the same physical point.
"""

import json
import os
import time

import cv2
import numpy as np

# ------------------------------------------------------------------ paths
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
CALIB_DIR = os.path.join(DATA_DIR, "calibration")
SETTINGS_PATH = os.path.join(CODE_DIR, "lf_settings.json")
LOG_DIRNAME = "_lf_log"   # sub-folder the capture GUI writes its logs to; skipped while watching

JPEG_EXTS = (".jpg", ".jpeg")
RAW_EXTS = (".cr3", ".cr2", ".dng")
OTHER_EXTS = (".png", ".tif", ".tiff", ".bmp")
IMAGE_EXTS = JPEG_EXTS + RAW_EXTS + OTHER_EXTS

# The R50 is APS-C: sensor about 22.3 mm wide, largest JPEG 6000 x 4000
R50_SENSOR_W_MM = 22.3
R50_FULL_SIZE = (6000, 4000)


# ------------------------------------------------------------------ 1. settings
DEFAULT_SETTINGS = {
    # background chessboard: number of inner corners (not squares) and square size
    "board_cols": 9,
    "board_rows": 6,
    "square_mm": 25.0,
    # intrinsics written by calibrate_r50.py; relative paths are relative to the code folder
    # intrinsics must match the photo format: CR3 -> r50_intrinsics_raw.json, JPEG -> r50_intrinsics_jpg.json
    "intrinsics_path": "../data/calibration/r50_intrinsics_raw.json",
    # rail: MS18 crank nominally 1.25 mm per turn; the two scout photos are 32 turns (40 mm) apart
    "mm_per_turn": 1.25,
    "scout_turns": 32,
    "scout_dir_name": "clockwise",
    # planner (section 6 of the project guide)
    # adaptive: after the scout, choose each next position from the views so far (coarse to fine) and stop when
    #           every gap is within the sampling limit or the depth has converged;
    # auto: evenly spaced plan from the scout disparity; fixed: one photo every fixed_step_turns turns
    "plan_mode": "adaptive",
    "adaptive_long": 500,         # resolution of the quick analysis between adaptive views (long side, px)
    "adaptive_conv_tol": 0.005,   # converged when the ROI depth percentiles change less than this per view
                                  # (or one depth plane of the quick analysis, whichever is larger)
    "adaptive_conv_measured": 0.02,  # ... and the reliably measured share of the ROI by at most this
    "adaptive_lf_views": 5,       # from this many views on, the light-field depth range replaces the scout's limit
    "adaptive_min_measured": 0.1, # ... if at least this share of the ROI is reliably measured
    "adaptive_relax": 2.0,        # once converged, stop if every gap is within this many times delta_max
    "fixed_step_turns": 1,
    # maximum number of views (the planner only uses them all when the scene needs it).
    # Run B: 17 views in about 11 min; 33 views = one per turn, about 20 min
    "budget": 33,
    "min_views": 5,
    "proc_long": 1500,
    "res_factors": [1.0, 0.75, 0.5],
    "min_baseline_frac": 0.75,
    "max_px_step": 1.0,
    "match_long": 750,
    "min_depth_mm": 300,      # nearest object the scout must see; the disparity search range follows from it
    "min_valid_frac": 0.2,
    # per-photo checks (project guide section 7, round 2, step 3)
    # position tolerance = max(pos_tol_mm, pos_tol_frac * spacing), but at most pos_tol_max_turns turns,
    # so one turn too many or too few is always caught
    "pos_tol_mm": 0.3,
    "pos_tol_frac": 0.25,
    "pos_tol_max_turns": 0.5,
    "sharp_min_ratio": 0.85,
    "bright_tol": 0.03,
    "overexp_frac": 0.01,
    # PnP orientation noise is about 0.02 deg on real photos (0.1-0.3 deg on synthetic ones). In the 11/03 run the
    # camera really turned 0.41 deg during the scout;
    # a 0.5 deg threshold called that noise, the mm per turn came out 13% short and every "crank N turns" after
    # that was wrong. 0.1 deg separates noise from real rotation
    "rot_trust_deg": 0.1,
    # scene tracking measures and compensates rotations; only warn the operator when it is large (loose clamp)
    "rot_warn_deg": 0.3,
    "off_axis_warn_mm": 1.0,
    "scout_pitch_tol": 0.15,
    # scene tracking: measure camera position and orientation from the background (chessboard masked out),
    # to check whether the chessboard was bumped
    "scene_check": True,
    "scene_min_points": 30,
    "scene_max_rms_px": 2.5,
    "cons_tol_mm": 0.6,          # board vs scene position gap above this = board moved (<= 0.16 mm when still)
    "board_rot_tol_deg": 0.15,   # board vs scene orientation gap above this = board turned (noise ~0.02 deg)
    # update "mm per turn" from the measured motion after every step (median). Switch off when replaying photos
    # that were taken following other instructions
    "learn_pitch": True,
    # texture check
    "weak_tex_std": 3.0,
    "weak_tex_ratio": 0.3,
    # extra-view check
    "reshoot_unreliable_frac": 0.15,
    "reshoot_max_extra": 4,
    "review_long": 600,
    "n_depths": 32,
    "conf_thr": 0.5,
    "amb_thr": 0.85,
    # image reading resolution
    "pose_long": 3000,
    "detect_long": 1600,
    "cache_long": 1000,
    # folder watching
    "poll_s": 0.5,
    # a 22 MB CR3 takes seconds over WiFi and may pause; the size must stay unchanged this long to count as done
    "stable_s": 1.5,
    # which photos to watch: raw = CR3 only (analysed when complete); jpg = JPEG only; auto = both, JPEG first
    "photo_format": "raw",
    "raw_wait_s": 4.0,           # auto mode only: with just a CR3, how long to wait for the JPEG
    "recursive": True,
    # projected texture: the projector is the computer's second screen
    "projector": False,
    "proj_x": 1920,
    "proj_y": 0,
    "proj_w": 1920,
    "proj_h": 1080,
    "proj_dot_px": 3,
    "proj_density": 0.5,
    # take the projector-on photo at every n-th position: 1 = every position; 2 = every other one
    # (half the extra shooting time)
    "proj_every": 2,
    # area of the projector screen that shows random dots (fractions x0, y0, x1, y1); the rest is black,
    # so the background chessboard and wall are not lit
    "proj_area": [0.0, 0.0, 1.0, 1.0],
    "beep": True,
}


SETTINGS_VERSION = 4
# Values known to be wrong in settings saved by older versions: the settings file overrides the defaults, so a
# changed default has no effect without migrating.
# A value given as a tuple (old default, new value) is only replaced when the user had not changed it;
# a dict maps old values to new ones (version 4: the crank directions used to be stored in Chinese)
_MIGRATIONS = {2: {"rot_warn_deg": 0.3, "rot_trust_deg": 0.1},
               3: {"budget": (17, 33)},
               4: {"scout_dir_name": {"\u987a\u65f6\u9488": "clockwise", "\u9006\u65f6\u9488": "counterclockwise"},
                   "plan_mode": ("auto", "adaptive")}}


def load_settings(path=SETTINGS_PATH):
    cfg = dict(DEFAULT_SETTINGS)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"Cannot read the settings file, using defaults: {e}")
            saved = None
        if saved is not None:
            ver = int(saved.get("settings_version", 1))
            for v in sorted(_MIGRATIONS):
                if ver < v:
                    for k, new in _MIGRATIONS[v].items():
                        if isinstance(new, tuple):
                            if saved.get(k, new[0]) == new[0]:
                                saved[k] = new[1]
                        elif isinstance(new, dict):
                            if saved.get(k) in new:
                                saved[k] = new[saved[k]]
                        else:
                            saved[k] = new
            cfg.update(saved)
            if ver < SETTINGS_VERSION:
                cfg["settings_version"] = SETTINGS_VERSION
                try:
                    save_settings(cfg, path)
                except OSError:
                    pass
    else:
        cfg["settings_version"] = SETTINGS_VERSION
        save_settings(cfg, path)
    return cfg


def save_settings(cfg, path=SETTINGS_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def resolve_path(p):
    # relative paths in the settings are always relative to the code folder, wherever the program is started
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(CODE_DIR, p))


# ------------------------------------------------------------------ 2. image reading
def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    # cv2.imread fails on non-ASCII paths; use np.fromfile + imdecode
    # IMREAD_IGNORE_ORIENTATION: do not rotate by EXIF, pixels stay in sensor order so the intrinsics match
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags | cv2.IMREAD_IGNORE_ORIENTATION)


def imwrite_unicode(path, img, params=None):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img, params or [])
    if ok:
        buf.tofile(path)
    return ok


def jpeg_size(path):
    # PIL reads only the header to get the size, without decoding pixels
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def _open_raw(path):
    # rawpy may fail on non-ASCII paths on Windows; passing a file object is the safe way
    import rawpy
    with open(path, "rb") as f:
        return rawpy.imread(f)


def read_raw_preview(path):
    """Embedded JPEG preview written by the camera into the CR3 (fast); half-size decode if there is none.
    Note: the embedded preview has the camera's distortion correction applied, so its geometry differs from the
    RAW decode and it cannot be used with RAW intrinsics. Analysis / measurement always uses load_photo."""
    import rawpy
    with _open_raw(path) as raw:
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                img = cv2.imdecode(np.frombuffer(thumb.data, np.uint8),
                                   cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if img is not None:
                    return img, "CR3 embedded JPEG preview"
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                return cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR), "CR3 embedded preview"
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            pass
        rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, half_size=True, user_flip=0)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "RAW half-size decode"


def read_raw_rgb(path, linear=False, half=False):
    """RAW decoding for calibration / measurement.
    user_flip=0 disables auto rotation; linear=True gives 16-bit linear data (gamma=1), otherwise 8-bit gamma.
    half=True: each 2x2 Bayer block becomes one pixel, 6000x4000 -> 3000x2000, 0.2 s, no interpolation;
    the geometry equals the full-size decode at half resolution, so full-size intrinsics just scale by 1/2.
    no_auto_bright=True keeps rawpy from stretching each image by its histogram; otherwise exposure changes would be
    hidden and the brightness check would not work."""
    with _open_raw(path) as raw:
        if linear:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, user_flip=0,
                                  gamma=(1, 1), output_bps=16, half_size=half)
        else:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, user_flip=0, half_size=half)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_photo(path, want_long=None):
    """Read a photo for analysis; returns (BGR image, how it was read).
    want_long: lower bound for the long side. A 6000x4000 JPEG is decoded at 1/2, 1/4 or 1/8 by libjpeg,
    which skips pixels during decoding and is several times faster than decoding at full size and shrinking."""
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTS:
        # exactly how calibrate_r50.py reads CR3 (just half size), so measurement matches the calibration geometry
        return read_raw_rgb(path, half=True), "CR3 half-size decode"
    if ext in JPEG_EXTS and want_long:
        w, h = jpeg_size(path)
        for r, flag in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                        (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if max(w, h) / r >= want_long:
                return imread_unicode(path, flag), f"JPEG 1/{r} decode"
    return imread_unicode(path), "full-size decode"


def _exif_dict(exif):
    # focal length and aperture are in the EXIF sub-IFD (0x8769), the camera model in the main IFD
    sub = exif.get_ifd(0x8769)

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    iso = sub.get(0x8827)
    if isinstance(iso, (tuple, list)):
        iso = iso[0] if iso else None
    return {
        "model": str(exif.get(0x0110, "")).strip("\x00 "),
        "lens": str(sub.get(0xA434, "")).strip("\x00 "),
        "focal_mm": num(sub.get(0x920A)),
        "fnumber": num(sub.get(0x829D)),
        "exposure_s": num(sub.get(0x829A)),
        "iso": num(iso),
        "time": str(sub.get(0x9003, "")),
    }


def read_exif(path):
    """EXIF of a JPEG, or of the JPEG preview embedded in a CR3: body, lens, focal length, aperture, shutter, ISO.

    Returns an empty dict when nothing can be read. A CR3 is not a JPEG and PIL cannot open it; Canon writes the EXIF
    into the embedded preview JPEG, which is used before calibration to check the focal length and aperture of a set.
    The file is opened separately just to extract the preview, without postprocess: rawpy crashes if it first
    decodes at full size and then calls extract_thumb on the same handle.
    """
    try:
        from PIL import Image
        ext = os.path.splitext(path)[1].lower()
        if ext in RAW_EXTS:
            import rawpy
            from io import BytesIO
            with _open_raw(path) as raw:
                thumb = raw.extract_thumb()
            if thumb.format != rawpy.ThumbFormat.JPEG:
                return {}
            with Image.open(BytesIO(thumb.data)) as im:
                return _exif_dict(im.getexif())
        with Image.open(path) as im:
            return _exif_dict(im.getexif())
    except Exception:
        return {}


# ------------------------------------------------------------------ 3. chessboard
def board_object_points(cols, rows, square_mm):
    # board plane is Z=0, origin at the first inner corner; row by row: (0,0),(1,0)...(cols-1,0),(0,1)...
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return obj


def order_corners(corners, pattern_size):
    """Fix the corner order to "rows left to right, columns top to bottom" (generalizes Lab4's
    order_chessboard_corners).
    Only rotations (rot90) are tried, never mirroring: a mirrored correspondence makes PnP return a wrong,
    left-handed pose.
    A non-square board can only be at 0 or 180 deg; a square board tries all four."""
    cols, rows = pattern_size
    grid = corners.reshape(rows, cols, 2)
    ks = (0, 1, 2, 3) if cols == rows else (0, 2)
    best, best_score = grid, -np.inf
    for k in ks:
        g = np.rot90(grid, k, axes=(0, 1))
        score = (g[:, -1, 0] - g[:, 0, 0]).mean() + (g[-1, :, 1] - g[0, :, 1]).mean()
        if score > best_score:
            best, best_score = g, score
    return np.ascontiguousarray(best.reshape(-1, 1, 2), dtype=np.float32)


def corner_spacing(corners, pattern_size):
    # smallest pixel distance between neighbouring corners, sets the sub-pixel window size
    cols, rows = pattern_size
    g = corners.reshape(rows, cols, 2)
    dx = np.linalg.norm(np.diff(g, axis=1), axis=2)
    dy = np.linalg.norm(np.diff(g, axis=0), axis=2)
    return float(min(np.median(dx), np.median(dy)))


SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)


def find_board(gray, pattern_size, detect_long=1600):
    """Find the chessboard inner corners; returns sorted (N,1,2) float32 at working resolution, or None.
    Coarse search on a reduced image first (fast), then sub-pixel refinement on the original (accurate)."""
    h, w = gray.shape[:2]
    s = min(1.0, detect_long / max(h, w))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(small, pattern_size, flags)
    if not ok:
        # when the classic detector fails, try the SB detector: more robust to uneven light and slight blur (as in Lab4)
        ok, c = cv2.findChessboardCornersSB(small, pattern_size,
                                            cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_EXHAUSTIVE)
    if not ok:
        return None

    # reduced-image coordinates -> original coordinates, pixel-centre aligned: x_orig = (x_small + 0.5) / s - 0.5
    c = ((c.astype(np.float64) + 0.5) / s - 0.5).astype(np.float32)
    # sub-pixel window: the full window 2*win+1 must be smaller than the corner spacing, or it reaches the next corner
    win = int(np.clip(0.3 * corner_spacing(c, pattern_size), 3, 25))
    c = cv2.cornerSubPix(gray, c, (win, win), (-1, -1), SUBPIX_CRITERIA)
    return order_corners(c, pattern_size)


COMMON_BOARDS = ((11, 8), (9, 6), (8, 6), (7, 7), (10, 7), (9, 7), (8, 5), (7, 5))


def guess_board_size(gray, skip, detect_long=1000):
    """When the configured inner-corner count finds no board, try common sizes.
    findChessboardCorners needs the exact inner-corner count: one off and nothing is found, however clear the board.
    In that case the operator must be told the setting is wrong, not left thinking it is exposure or focus."""
    h, w = gray.shape[:2]
    s = min(1.0, detect_long / max(h, w))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    for pattern in COMMON_BOARDS:
        if pattern != tuple(skip) and cv2.findChessboardCorners(small, pattern, flags)[0]:
            return pattern
    return None


def outer_corner_polygon(corners, pattern_size):
    # quadrilateral of the four outermost inner corners, used as "the chessboard area"
    cols, rows = pattern_size
    c = corners.reshape(-1, 2)
    return c[[0, cols - 1, cols * rows - 1, cols * (rows - 1)]]


# ------------------------------------------------------------------ 4. intrinsics
def scale_intrinsics(K, from_size, to_size):
    """Rescale intrinsics to another resolution. Focal lengths scale directly; the principal point is pixel-centre
    aligned: c' = (c + 0.5) * s - 0.5. Distortion is defined on normalized coordinates and does not change."""
    sx = to_size[0] / from_size[0]
    sy = to_size[1] / from_size[1]
    K = np.asarray(K, np.float64)
    K2 = K.copy()
    K2[0, 0] = K[0, 0] * sx
    K2[0, 1] = K[0, 1] * sx
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 1] = K[1, 1] * sy
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K2


class Intrinsics:
    def __init__(self, K, dist, size, source="jpg", calibrated=True, path="", info=""):
        self.K = np.asarray(K, np.float64).reshape(3, 3)
        self.dist = np.asarray(dist, np.float64).reshape(-1)
        self.size = (int(size[0]), int(size[1]))
        self.source = source
        self.calibrated = calibrated
        self.path = path
        self.info = info

    def for_size(self, size):
        sx, sy = size[0] / self.size[0], size[1] / self.size[1]
        if abs(sx - sy) > 0.01 * max(sx, sy):
            raise ValueError(f"Photo size {size[0]}x{size[1]} and calibration size {self.size[0]}x{self.size[1]} "
                             f"have different aspect ratios (portrait, cropped or a different aspect setting?)")
        return scale_intrinsics(self.K, self.size, size), self.dist.copy()

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        info = f"RMS {d.get('rms_px', float('nan')):.3f} px, {d.get('n_used', '?')} images"
        return cls(d["K"], d["dist"], d["image_size"], d.get("source", "jpg"), True, path, info)

    @classmethod
    def approx(cls, size=R50_FULL_SIZE, focal_mm=18.0):
        # before calibration, estimate from "focal length / pixel size"; enough to run the flow, not for measuring
        f = focal_mm * size[0] / R50_SENSOR_W_MM
        K = [[f, 0, size[0] / 2 - 0.5], [0, f, size[1] / 2 - 0.5], [0, 0, 1]]
        return cls(K, np.zeros(5), size, "approx", False, "",
                   f"uncalibrated: estimated from {focal_mm:g} mm and a {R50_SENSOR_W_MM} mm wide sensor")

    def describe(self):
        name = os.path.basename(self.path) if self.path else "estimate"
        return (f"{name} ({self.size[0]}x{self.size[1]}, fx={self.K[0, 0]:.1f}, {self.info})")


def save_intrinsics_json(path, K, dist, image_size, extra=None):
    d = {"K": np.asarray(K).tolist(), "dist": np.asarray(dist).reshape(-1).tolist(),
         "image_size": [int(image_size[0]), int(image_size[1])]}
    d.update(extra or {})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------ 5. folder watching
def kind_of(path):
    return "raw" if os.path.splitext(path)[1].lower() in RAW_EXTS else "jpg"


def list_images(folder, recursive=True, kind="auto"):
    """kind: raw lists CR3 only, jpg lists JPEG and other plain images, auto lists everything."""
    out = []
    for root, dirs, files in os.walk(folder):
        # skip our own log folder and hidden folders
        dirs[:] = [d for d in dirs if d != LOG_DIRNAME and not d.startswith(".")]
        for name in files:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS and not name.startswith("."):
                p = os.path.join(root, name)
                if kind == "auto" or kind_of(p) == kind:
                    out.append(p)
        if not recursive:
            break
    return out


def capture_key(path):
    # files in the same folder with the same stem (IMG_0012.JPG / IMG_0012.CR3) belong to one shot
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return os.path.join(os.path.dirname(path), stem)


class FolderWatcher:
    """Each poll() scans the folder and returns new shots that are completely written.
    Complete means: the file size has not changed for stable_s seconds and the file opens read-only.
    kind="raw" watches CR3 only and returns it when complete; kind="jpg" watches JPEG only; kind="auto" watches both:
    over WiFi EOS Utility delivers RAW+JPEG one after the other, the JPEG is analysed as soon as it arrives,
    and with only a RAW we wait up to raw_wait_s seconds for the JPEG.
    EOS Utility may create dated sub-folders, so scanning is recursive by default.
    已经整理好的实拍不是这种嵌套：JPG 已删除，CR3 直接在每一组目录下
    （data/<组名>/<文件名>.CR3）。读这些成片时先在组目录本层按文件名找，
    不要再拼已经删掉的时间戳子文件夹。这里仍递归扫描，是为了拍摄过程中
    EOS Utility 若又新建子文件夹，新到的 CR3 也不会被漏掉。"""

    def __init__(self, folder, stable_s=1.5, raw_wait_s=4.0, recursive=True, ignore_existing=True,
                 kind="auto"):
        self.folder = folder
        self.stable_s = stable_s
        self.raw_wait_s = 0.0 if kind == "raw" else raw_wait_s
        self.recursive = recursive
        self.kind = kind
        self.files = {}       # path -> [size, time the size stopped changing]
        self.groups = {}      # key -> {"jpg", "raw", "first", "emitted"}
        self.waiting = []     # shots seen but not yet handed to analysis; the GUI shows "transferring"
        if ignore_existing:
            for p in list_images(folder, recursive):
                key = capture_key(p)
                self.groups.setdefault(key, {"jpg": None, "raw": None, "first": 0.0, "emitted": True})

    @staticmethod
    def _readable(path):
        try:
            with open(path, "rb"):
                return True
        except OSError:
            return False

    def _stable(self, path, now):
        try:
            size = os.path.getsize(path)
        except OSError:
            return False
        rec = self.files.get(path)
        if rec is None or rec[0] != size:
            self.files[path] = [size, now]
            return False
        return size > 0 and now - rec[1] >= self.stable_s and self._readable(path)

    def poll(self, now=None):
        """Returns (list of new shots, list of late RAWs). A new shot is a dict: path (file to analyse), jpg, raw,
        key."""
        now = time.time() if now is None else now
        ready, late_raw = [], []
        everything = list_images(self.folder, self.recursive)
        for p in everything:
            if self.kind != "auto" and kind_of(p) != self.kind:
                continue
            key = capture_key(p)
            g = self.groups.setdefault(key, {"jpg": None, "raw": None, "first": now, "emitted": False})
            ext = os.path.splitext(p)[1].lower()
            slot = "raw" if ext in RAW_EXTS else "jpg"
            if g[slot] == p and slot == "raw" and g.get("raw_ok"):
                continue
            if not self._stable(p, now):
                continue
            if slot == "raw":
                if g["emitted"] and not g.get("raw_ok") and g["first"] > 0:
                    late_raw.append((key, p))
                g["raw"], g["raw_ok"] = p, True
            else:
                g["jpg"] = p

        for key, g in self.groups.items():
            if g["emitted"]:
                continue
            if g["jpg"]:
                path = g["jpg"]
            elif g["raw"] and now - g["first"] >= self.raw_wait_s:
                path = g["raw"]
            else:
                continue
            g["emitted"] = True
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = now
            ready.append({"key": key, "path": path, "jpg": g["jpg"], "raw": g["raw"] or "", "mtime": mtime})
        # sort by modification time: when several arrive in one scan, the earlier shot goes first (time = position)
        ready.sort(key=lambda c: (c["mtime"], c["path"]))
        # over WiFi the JPEG arrives seconds before the CR3; meanwhile this tells the operator nothing is stuck
        self.waiting = sorted({os.path.basename(k) for k in map(capture_key, everything)
                               if not self.groups.get(k, {"emitted": False})["emitted"]})
        return ready, late_raw
