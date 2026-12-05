import cv2
import numpy as np
import os
import sys
import time
import threading
import importlib.util
from pypylon import pylon
from pypylon import genicam

# Task 5. 固定内参，只对当前画面求外参。
# 画面必须来自标定用的 Basler。daA2500-14uc 全幅约 2592×1944，
# 每帧都做棋盘检测会把取图堵住，所以这里分成两条线：
# 主线程只负责取最新一帧并显示；后台线程跟踪角点并更新立方体。

root_dir = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(root_dir, "calibration_data.npz"))
intrinsic_matrix = data["intrinsic_matrix"].astype(np.float64)
distortion = data["distortion"].astype(np.float64)

pattern_size = (7, 7)
square_size = 17.0
obj_world_3D = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
obj_world_3D[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
obj_world_3D *= square_size

L = 17.0
cube_3D_points = np.float32([
    [0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0],
    [0, 0, L], [L, 0, L], [L, L, L], [0, L, L],
])

grab_file = os.path.join(os.path.dirname(root_dir), "PythonGrabBasler", "grab_basler1.1.py")
spec = importlib.util.spec_from_file_location("grab_basler", grab_file)
grab_basler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grab_basler)


def align_down(node, target):
    # Basler 的宽、高和偏移必须落在 Min 与 Max 之间，并且是 Inc 的整数倍。
    inc = max(int(node.Inc), 1)
    minimum = int(node.Min)
    maximum = int(node.Max)
    value = min(max(int(target), minimum), maximum)
    value = minimum + ((value - minimum) // inc) * inc
    return int(min(value, maximum))


def apply_center_roi(camera, camera_matrix):
    # 全幅 RGB 每帧约 15 MB，检测跟不上时 LatestImageOnly 会丢掉中间帧，棋盘看起来就在跳。
    # 取中心约一半的画面：像素数降到大约 1/4，焦距不变，主点减去裁切偏移。
    full_w = int(camera.Width.Max)
    full_h = int(camera.Height.Max)
    camera.OffsetX.SetValue(int(camera.OffsetX.Min))
    camera.OffsetY.SetValue(int(camera.OffsetY.Min))
    width = align_down(camera.Width, full_w // 2)
    height = align_down(camera.Height, full_h // 2)
    camera.Width.SetValue(width)
    camera.Height.SetValue(height)
    offset_x = align_down(camera.OffsetX, max(0, (full_w - width) // 2))
    offset_y = align_down(camera.OffsetY, max(0, (full_h - height) // 2))
    camera.OffsetX.SetValue(offset_x)
    camera.OffsetY.SetValue(offset_y)

    adjusted = camera_matrix.copy()
    adjusted[0, 2] -= offset_x
    adjusted[1, 2] -= offset_y
    print(f"实时画面裁切为 {width}×{height}，偏移 ({offset_x}, {offset_y})")
    return adjusted


def build_undistort_maps(camera_matrix, dist_coeffs, image_size):
    # 边缘发弯来自镜头畸变，不是没对上焦。用标定结果把工作图拉直，
    # 后面的角点和立方体都画在拉直后的图上，因此畸变系数改为 0。
    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, image_size, 0, image_size)
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, new_matrix, image_size, cv2.CV_16SC2)
    return new_matrix, map1, map2


def draw_cube(image, rvec, tvec, camera_matrix):
    img_points, _ = cv2.projectPoints(cube_3D_points, rvec, tvec, camera_matrix, None)
    img_points = np.int32(img_points).reshape(-1, 2)
    bottom = img_points[0:4]
    top = img_points[4:8]
    cv2.polylines(image, [bottom], True, (0, 255, 0), 3)
    cv2.polylines(image, [top], True, (0, 0, 255), 3)
    for i in range(4):
        cv2.line(image, bottom[i], top[i], (255, 0, 0), 3)


class PoseTracker(threading.Thread):
    def __init__(self, camera_matrix):
        super().__init__(daemon=True)
        self.camera_matrix = camera_matrix
        self.pending = None
        self.pose = None
        self.failures = 0
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop_flag = False
        self.prev_gray = None
        self.prev_pts = None
        self.prev_obj = None
        self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)

    def submit(self, gray):
        # 只保留最新灰度图。检测还没结束时，旧帧直接丢掉，避免越积越慢。
        with self.lock:
            self.pending = gray
        self.wake.set()

    def snapshot(self):
        with self.lock:
            if self.pose is None:
                return None
            return self.pose[0].copy(), self.pose[1].copy()

    def stop(self):
        self.stop_flag = True
        self.wake.set()

    def run(self):
        while not self.stop_flag:
            self.wake.wait(0.05)
            self.wake.clear()
            with self.lock:
                gray = self.pending
                self.pending = None
            if gray is None or self.stop_flag:
                continue
            self._update(gray)

    def _update(self, gray):
        tracked = self._track(gray)
        if tracked:
            self.failures = 0
            return
        self.failures += 1
        if self._detect(gray):
            self.failures = 0
            return
        # 偶尔一帧没跟上时先留着上一块立方体，连续失败再拿掉，避免一闪而过。
        if self.failures > 8:
            with self.lock:
                self.pose = None
            self.prev_gray = None
            self.prev_pts = None
            self.prev_obj = None

    def _track(self, gray):
        if self.prev_gray is None or self.prev_pts is None or self.prev_obj is None:
            return False
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None,
            winSize=(21, 21), maxLevel=3, criteria=self.criteria)
        if next_pts is None or status is None:
            return False
        good = status.reshape(-1).astype(bool)
        if int(good.sum()) < 30:
            return False
        # 跟丢的点不能再和原来的三维点配对，只把仍然跟踪到的点送进 solvePnP。
        return self._accept_pose(self.prev_obj[good], next_pts[good], gray)

    def _detect(self, gray):
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        if not found:
            return False
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), self.criteria)
        return self._accept_pose(obj_world_3D, corners, gray)

    def _accept_pose(self, obj_points, img_points, gray):
        guess = self.snapshot()
        ok, rvec, tvec = cv2.solvePnP(
            obj_points,
            img_points,
            self.camera_matrix,
            None,
            rvec=None if guess is None else guess[0],
            tvec=None if guess is None else guess[1],
            useExtrinsicGuess=guess is not None,
        )
        if not ok:
            return False
        projected, _ = cv2.projectPoints(obj_points, rvec, tvec, self.camera_matrix, None)
        error = cv2.norm(img_points, projected, cv2.NORM_L2) / np.sqrt(len(projected))
        if error > 3.0:
            return False
        with self.lock:
            self.pose = (rvec, tvec)
        self.prev_gray = gray
        self.prev_pts = img_points.reshape(-1, 1, 2).astype(np.float32)
        self.prev_obj = np.asarray(obj_points, np.float32).reshape(-1, 3)
        return True


camera = grab_basler.OpenFirstCamera()
if camera is None:
    print("没有找到 Basler 相机。请确认 USB 已连接，并关闭 pylon Viewer。")
    sys.exit(1)

tracker = None
try:
    grab_basler.SetCamera(camera, grab_basler.default_cameraSettings)
    try:
        work_matrix = apply_center_roi(camera, intrinsic_matrix)
    except genicam.GenericException as exc:
        print("无法裁切画面，改为使用全幅:", exc)
        work_matrix = intrinsic_matrix.copy()
    grab_basler.PrintInfo(camera)

    image_size = (int(camera.Width.GetValue()), int(camera.Height.GetValue()))
    new_matrix, map1, map2 = build_undistort_maps(work_matrix, distortion, image_size)
    tracker = PoseTracker(new_matrix)
    tracker.start()

    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    frames = 0
    fps_stamp = time.perf_counter()
    fps_text = "0.0 fps"

    while camera.IsGrabbing():
        grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
        if not grab_result.GrabSucceeded():
            print("取图失败:", grab_result.ErrorCode, grab_result.ErrorDescription)
            grab_result.Release()
            continue

        image = grab_basler.GrabArrayToBgr(camera, grab_result.Array)
        grab_result.Release()
        # remap 使用事先算好的表，比每帧调用 undistort 快。
        image = cv2.remap(image, map1, map2, cv2.INTER_LINEAR)
        tracker.submit(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

        pose = tracker.snapshot()
        if pose is not None:
            draw_cube(image, pose[0], pose[1], new_matrix)

        frames += 1
        now = time.perf_counter()
        if now - fps_stamp >= 1.0:
            fps_text = f"{frames / (now - fps_stamp):.1f} fps"
            frames = 0
            fps_stamp = now
        cv2.putText(image, fps_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        display = image
        if image.shape[1] > 960:
            display = cv2.resize(image, None, fx=960 / image.shape[1], fy=960 / image.shape[1])
        cv2.imshow("AR Real-time", display)
        key = cv2.waitKey(1)
        if key == ord("q") or key == ord("Q"):
            break
except genicam.GenericException as exc:
    print("Basler 异常。若提示设备被占用，请先关闭 pylon Viewer。")
    print(exc)
finally:
    if tracker is not None:
        tracker.stop()
        tracker.join(timeout=1.0)
    if camera.IsGrabbing():
        camera.StopGrabbing()
    if camera.IsOpen():
        camera.Close()
    cv2.destroyAllWindows()
