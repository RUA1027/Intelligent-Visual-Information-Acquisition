# -*- coding: utf-8 -*-
"""
Synthetic test scene: a pinhole camera translating along the world X axis, the scene made of textured planes.
Used to check the numbers of lf_analysis / calibrate_r50 / lf_capture_gui without a camera or rail.
All geometric ground truth is known. Results only show that the code logic is right; they are not
experimental accuracy.

Conventions: the camera looks along +Z, x to the right, y down. At the start the camera is at the world origin;
after k turns it is at (k * pitch, 0, 0).
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lf_common import imwrite_unicode, scale_intrinsics  # noqa: E402


def noise_texture(h, w, rng, scales=(3, 9, 27), contrast=45, mean=135, tint=(1, 1, 1)):
    # random blobs at several scales, a bit like a real object surface
    tex = np.zeros((h, w), np.float32)
    for s in scales:
        n = rng.standard_normal((h // s + 2, w // s + 2)).astype(np.float32)
        tex += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    tex = mean + contrast * (tex - tex.mean()) / (tex.std() + 1e-6)
    out = np.dstack([tex * t for t in tint])
    return np.clip(out, 0, 255).astype(np.uint8)


def board_texture(cols, rows, sq_px, margin_px):
    nx, ny = cols + 1, rows + 1
    H, W = ny * sq_px + 2 * margin_px, nx * sq_px + 2 * margin_px
    img = np.full((H, W), 235, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                img[margin_px + j * sq_px: margin_px + (j + 1) * sq_px,
                    margin_px + i * sq_px: margin_px + (i + 1) * sq_px] = 25
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


class SynthScene:
    def __init__(self, size=(2400, 1600), f=1920.0, board=(9, 6), square=25.0, depths=(450, 520, 600),
                 pitch_true=1.25, dist=None, seed=1, weak=False, ss=2):
        self.size = size
        self.K = np.array([[f, 0, size[0] / 2 - 0.5], [0, f, size[1] / 2 - 0.5], [0, 0, 1]], np.float64)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64)
        self.board = board
        self.square = square
        self.pitch = pitch_true
        self.ss = ss
        self.rng = np.random.default_rng(seed)
        self.planes = []
        self.depths = list(depths)
        self._map = None

        # background wall
        wall = noise_texture(900, 1400, self.rng, contrast=25, mean=120)
        self._add_plane(wall, ppm=0.5, origin=(-1400, -900, 1100), a=(1, 0, 0), b=(0, 1, 0))

        # background chessboard: back left, turned 15 deg about the vertical axis (not facing the camera exactly,
        # like the real setup)
        th = np.radians(15)
        self.b_a = np.array([np.cos(th), 0, np.sin(th)])
        self.b_b = np.array([0.0, 1.0, 0.0])
        self.b_n = np.cross(self.b_a, self.b_b)
        self.b_O = np.array([-440.0, -60.0, 860.0])      # world coordinates of the first inner corner
        ppm = 6.0
        sq_px = int(round(square * ppm))
        margin = sq_px
        tex = board_texture(board[0], board[1], sq_px, margin)
        off = (margin + sq_px - 0.5) / ppm               # position of the first inner corner in the texture (mm)
        self._add_plane(tex, ppm, self.b_O - off * self.b_a - off * self.b_b, self.b_a, self.b_b)
        self._board = self.planes[-1]

        # foreground objects: one textured plate per depth, centre-right in the frame
        n = len(depths)
        for i, z in enumerate(sorted(depths, reverse=True)):
            w_mm = 0.30 * z
            h_mm = 0.42 * z
            x = 0.02 * z + (i - (n - 1) / 2) * 0.17 * z
            y = -0.20 * z
            ppm_o = 4.0
            th_, tw_ = int(h_mm * ppm_o), int(w_mm * ppm_o)
            if weak:
                tex = noise_texture(th_, tw_, self.rng, contrast=0.8, mean=215)
            else:
                tint = [(1.0, 0.9, 0.8), (0.8, 0.95, 1.0), (0.9, 1.0, 0.85), (1.0, 0.8, 0.95)][i % 4]
                tex = noise_texture(th_, tw_, self.rng, tint=tint)
            self._add_plane(tex, ppm_o, (x, y, z), (1, 0, 0), (0, 1, 0))
            # what the surface looks like with the projector on: fixed random dots (about 1.5 mm each) on it.
            # The projector does not move, so the dots are fixed on the surface and can be painted into the
            # texture; the chessboard and the wall are outside the projection area
            p = self.planes[-1]
            cell = max(2, int(round(1.5 * ppm_o)))
            drng = np.random.default_rng(seed + 100 + i)       # separate random generator so the object texture itself is unchanged
            dots = (drng.random((th_ // cell + 1, tw_ // cell + 1)) < 0.5).astype(np.float32)
            dots = cv2.resize(dots, (tw_, th_), interpolation=cv2.INTER_NEAREST)[..., None]
            p["proj_tex"] = np.clip(tex.astype(np.float32) * (0.55 + 0.65 * dots), 0, 255).astype(np.uint8)
        self.planes.sort(key=lambda p: -p["depth"])

    def _add_plane(self, tex, ppm, origin, a, b):
        O, a, b = (np.asarray(v, np.float64) for v in (origin, a, b))
        c = O + a * tex.shape[1] / ppm / 2 + b * tex.shape[0] / ppm / 2
        self.planes.append({"tex": tex, "ppm": ppm, "O": O, "a": a, "b": b, "depth": float(c[2])})

    def roi_for_objects(self):
        # ground-truth ROI: extent of all foreground objects in the start camera (normalized), replaces manual drawing
        fg = [p for p in self.planes if p["depth"] < 800]
        xs, ys = [], []
        for p in fg:
            h, w = p["tex"].shape[:2]
            for u, v in ((0, 0), (w, 0), (0, h), (w, h)):
                P = p["O"] + p["a"] * u / p["ppm"] + p["b"] * v / p["ppm"]
                xs.append(self.K[0, 0] * P[0] / P[2] + self.K[0, 2])
                ys.append(self.K[1, 1] * P[1] / P[2] + self.K[1, 2])
        W, H = self.size
        return (max(min(xs) / W, 0.0) + 0.01, max(min(ys) / H, 0.0) + 0.01,
                min(max(xs) / W, 1.0) - 0.04, min(max(ys) / H, 1.0) - 0.01)

    def move_board(self, yaw_deg=0.0, shift_mm=(0.0, 0.0, 0.0)):
        """Simulate someone bumping the background chessboard: turn it by yaw_deg about the vertical axis through its
        centre, then shift it by shift_mm (world coordinates). Later photos show the board at the new place; the
        ground truth b_O / b_a / b_n is updated too."""
        p = self._board
        h, w = p["tex"].shape[:2]
        c = p["O"] + p["a"] * w / p["ppm"] / 2 + p["b"] * h / p["ppm"] / 2
        R = cv2.Rodrigues(np.array([0.0, np.radians(yaw_deg), 0.0]))[0]
        t = np.asarray(shift_mm, np.float64)
        p["O"] = c + R @ (p["O"] - c) + t
        p["a"], p["b"] = R @ p["a"], R @ p["b"]
        self.b_O = c + R @ (self.b_O - c) + t
        self.b_a, self.b_b, self.b_n = R @ self.b_a, R @ self.b_b, R @ self.b_n

    def camera_center_world(self, turns):
        return np.array([turns * self.pitch, 0.0, 0.0])

    def camera_center_board(self, turns):
        # ground truth: camera centre in chessboard coordinates
        d = self.camera_center_world(turns) - self.b_O
        return np.array([d @ self.b_a, d @ self.b_b, d @ self.b_n])

    def _distort_map(self):
        if self._map is None:
            W, H = self.size
            xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            pts = np.stack([xx.ravel(), yy.ravel()], 1).reshape(-1, 1, 2).astype(np.float64)
            und = cv2.undistortPoints(pts, self.K, self.dist, P=self.K).reshape(H, W, 2).astype(np.float32)
            self._map = (und[..., 0], und[..., 1])
        return self._map

    def render(self, turns, rot_deg=(0, 0, 0), motion_blur=0, gain=1.0, occlude=False, noise=1.5, offset_mm=0.0,
               projector=False):
        W, H = self.size
        ss = self.ss
        K = scale_intrinsics(self.K, (W, H), (W * ss, H * ss))
        R = cv2.Rodrigues(np.radians(np.asarray(rot_deg, np.float64)))[0]
        C = np.array([turns * self.pitch + offset_mm, 0.0, 0.0])
        canvas = np.zeros((H * ss, W * ss, 3), np.float32)
        for p in self.planes:
            G = np.column_stack([R @ p["a"] / p["ppm"], R @ p["b"] / p["ppm"], R @ (p["O"] - C)])
            Hm = K @ G
            tex = p["proj_tex"] if projector and "proj_tex" in p else p["tex"]
            warped = cv2.warpPerspective(tex, Hm, (W * ss, H * ss), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.ones(p["tex"].shape[:2], np.float32), Hm, (W * ss, H * ss),
                                       flags=cv2.INTER_LINEAR)[..., None]
            canvas = canvas * (1 - mask) + warped.astype(np.float32) * mask
        img = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
        if self.dist.any():
            img = cv2.remap(img, *self._distort_map(), cv2.INTER_LINEAR)
        if motion_blur > 0:
            k = np.zeros((motion_blur, motion_blur), np.float32)
            k[motion_blur // 2, :] = 1.0 / motion_blur
            img = cv2.filter2D(img, -1, k)
        if occlude:
            # cover part of the chessboard (a hand or a cable)
            cv2.rectangle(img, (int(0.05 * W), int(0.25 * H)), (int(0.27 * W), int(0.6 * H)), (60, 70, 80), -1)
        img = img * gain + self.rng.normal(0, noise, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def depth_map(self, turns, rot_deg=(0, 0, 0), offset_mm=0.0):
        """Ground-truth depth map (camera Z in mm; 0 where nothing is hit), same camera pose as render().
        Used to simulate a depth camera and test the registration and comparison in realsense_ref.py."""
        W, H = self.size
        R = cv2.Rodrigues(np.radians(np.asarray(rot_deg, np.float64)))[0]
        C = np.array([turns * self.pitch + offset_mm, 0.0, 0.0])
        xx, yy = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        d_cam = np.stack([(xx - self.K[0, 2]) / self.K[0, 0], (yy - self.K[1, 2]) / self.K[1, 1], np.ones_like(xx)], -1)
        d_world = d_cam @ R                      # X_cam = R(X_world - C) -> direction d_world = R^T d_cam
        Z = np.full((H, W), np.inf)
        for p in self.planes:
            h, w = p["tex"].shape[:2]
            n = np.cross(p["a"], p["b"])
            den = d_world @ n
            lam = ((p["O"] - C) @ n) / np.where(np.abs(den) > 1e-12, den, 1e-12)
            rel = C + lam[..., None] * d_world - p["O"]
            u, v = rel @ p["a"] * p["ppm"], rel @ p["b"] * p["ppm"]
            hit = (lam > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            Z = np.where(hit & (lam < Z), lam, Z)        # d_cam has z = 1, so lambda is the camera Z
        return np.where(np.isfinite(Z), Z, 0.0).astype(np.float32)

    def save(self, path, img, quality=95):
        imwrite_unicode(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
