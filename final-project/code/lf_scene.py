# -*- coding: utf-8 -*-
"""
Light-field closed-loop capture - scene tracking: a second position measurement that does not use the chessboard

Chessboard PnP measures the pose of the camera *relative to the chessboard*. If the board moves, every later
position is wrong and PnP cannot notice (real run on 11/03: the board turned 0.88 deg at photo 9, and 6 of the
following 16 views were off by 1.3-5.8 mm).
This module only looks at the background (SIFT features) and measures the camera position independently:

    When the camera moves s (mm) along the rail and turns by a small angle w, a scene point at depth Z moves by
        displacement = s * (1/Z) * g_p  +  J_p * w
    g_p: pixel motion of this point for 1 mm along the rail at 1 mm depth; depends only on its image position
    J_p: Jacobian of a camera rotation; also depends only on the image position

After both scout photos are taken, the chessboard baseline calibrates 1/Z of every point; afterwards any new photo
gives s and w back from these points (4 unknowns, hundreds of points, least squares). Compared with the chessboard:
    scene says the camera did not turn, chessboard says it did   -> the chessboard moved
    the two positions disagree a lot                             -> the chessboard moved (or slipped)
    the scene also says the camera turned                        -> the camera really turned
Validated on the 33 real photos of 11/03: with the board still, scene and chessboard agree within 0.00-0.16 mm and
the frame-to-frame rotation noise is about 0.01 deg; refocusing with the scene poses reaches 85% of the ROI
sharpness of a single photo (35% with the chessboard alone).
"""

import cv2
import numpy as np


def scene_features(preview, K, dist, board_poly=None, n=3000):
    """SIFT features on the preview, with the chessboard masked out (the board may move, so it is not scene).
    Returns undistorted ideal pixel coordinates (N,2) and descriptors (N,128)."""
    gray = cv2.equalizeHist(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))
    mask = None
    if board_poly is not None:
        mask = np.full(gray.shape, 255, np.uint8)
        c = board_poly.mean(0)
        cv2.fillConvexPoly(mask, np.round(c + (board_poly - c) * 1.4).astype(np.int32), 0)
    kps, desc = cv2.SIFT_create(nfeatures=n).detectAndCompute(gray, mask)
    if desc is None or len(kps) < 10:
        return np.zeros((0, 2), np.float32), None
    pts = np.float64([k.pt for k in kps]).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, dist, P=K).reshape(-1, 2)
    return und.astype(np.float32), desc


def match_features(desc_a, desc_b, ratio=0.75):
    """Nearest-neighbour matching with Lowe's ratio test; returns the indices on both sides."""
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    ia, ib = [], []
    for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            ia.append(pair[0].queryIdx)
            ib.append(pair[0].trainIdx)
    return np.array(ia, int), np.array(ib, int)


def rotation_jacobian(xn):
    """Motion d(x)/d(w) of normalized image points for a small camera rotation w, shape (n,2,3).
    Convention X_new ~= (I + [w]x) X_old, the same as cv2.Rodrigues rotation vectors."""
    x, y = xn[:, 0], xn[:, 1]
    J = np.zeros((len(x), 2, 3))
    J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = -x * y, 1 + x * x, -y
    J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = -(1 + y * y), x * y, x
    return J


class SceneTracker:
    """Anchored at the first scout photo: remembers its scene points and estimates 1/Z of each point step by step.
    The position s uses the rail coordinate (anchor photo at s = 0); w is the camera rotation relative to the
    anchor photo (radians)."""

    def __init__(self, pts, desc, K, u_cam):
        self.pts = pts.astype(np.float64)
        self.desc = desc
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        xn = (self.pts - [cx, cy]) / [fx, fy]
        x, y = xn[:, 0], xn[:, 1]
        ux, uy, uz = np.asarray(u_cam, np.float64) / np.linalg.norm(u_cam)
        # moving the camera 1 mm along u moves a point at depth Z by g_p / Z pixels
        # (g_p is nearly the same everywhere when u is almost perpendicular to the optical axis)
        self.g = np.stack([fx * (x * uz - ux), fy * (y * uz - uy)], 1)
        self.J = rotation_jacobian(xn) * np.array([fx, fy])[None, :, None]
        self.num = np.zeros(len(x))
        self.den = np.zeros(len(x))
        self.inv_z = np.full(len(x), np.nan)

    def ready_points(self):
        return int(np.sum(self.inv_z > 0))

    def displacement(self, pts, desc):
        ia, ib = match_features(self.desc, desc)
        return ia, pts[ib].astype(np.float64) - self.pts[ia]

    def add(self, idx, disp, s, omega):
        """With this photo's position s and rotation w known, update 1/Z of each point (per-point least squares)."""
        if abs(s) < 1.0 or len(idx) == 0:
            return
        res = disp - np.einsum("nij,j->ni", self.J[idx], np.asarray(omega, np.float64))
        g = self.g[idx]
        gn = g / np.linalg.norm(g, axis=1, keepdims=True)
        perp = res[:, 0] * -gn[:, 1] + res[:, 1] * gn[:, 0]
        ok = np.abs(perp) < 2.0            # large motion perpendicular to the parallax direction = mismatch or mover
        self.num[idx[ok]] += s * np.sum(res[ok] * g[ok], 1)
        self.den[idx[ok]] += s * s * np.sum(g[ok] ** 2, 1)
        v = self.den > 0
        self.inv_z[v] = self.num[v] / self.den[v]

    def add_view(self, pts, desc, s, omega):
        idx, disp = self.displacement(pts, desc)
        self.add(idx, disp, s, omega)

    def locate(self, pts, desc, min_points=30):
        """Position s (mm) and camera rotation w (relative to the anchor photo) of a new photo.
        4 unknowns, 2 equations per point, iterative outlier rejection (people walking, reflections, mismatches)."""
        idx, disp = self.displacement(pts, desc)
        if len(idx) == 0:
            return None
        iz = self.inv_z[idx]
        keep = np.isfinite(iz) & (iz > 0)
        idx, disp, iz = idx[keep], disp[keep], iz[keep]
        if len(idx) < min_points:
            return None
        A = np.zeros((2 * len(idx), 4))
        A[:, 0] = (self.g[idx] * iz[:, None]).reshape(-1)
        A[:, 1:] = self.J[idx].reshape(-1, 3)
        b = disp.reshape(-1)
        w = np.ones(len(idx), bool)
        for _ in range(8):
            W = np.repeat(w, 2)
            sol = np.linalg.lstsq(A[W], b[W], rcond=None)[0]
            r = np.linalg.norm((A @ sol - b).reshape(-1, 2), axis=1)
            sig = 1.4826 * np.median(r[w]) + 1e-6
            w_new = r < max(3 * sig, 1.0)
            if w_new.sum() < min_points or (w_new == w).all():
                break
            w = w_new
        n = int(w.sum())
        if n < min_points:
            return None
        W = np.repeat(w, 2)
        rms = float(np.sqrt(np.mean(r[w] ** 2)))
        cov = rms ** 2 / 2 * np.linalg.pinv(A[W].T @ A[W])
        return {"s": float(sol[0]), "omega": sol[1:].copy(), "rms_px": rms,
                "s_std": float(np.sqrt(max(cov[0, 0], 0))), "n": n, "idx": idx[w], "disp": disp[w]}
