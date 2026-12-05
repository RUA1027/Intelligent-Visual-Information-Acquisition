import os
import cv2
import numpy as np

root_dir = os.path.dirname(os.path.abspath(__file__))
lab5_dir = os.path.dirname(root_dir)
photo_dir = os.path.join(lab5_dir, "lab5 photos")
left_dir = os.path.join(photo_dir, "left")
right_dir = os.path.join(photo_dir, "right")
output_dir = os.path.join(root_dir, "old_results")
os.makedirs(output_dir, exist_ok=True)

def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def save_image(path, img):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img)[1].tofile(path)

calib = np.load(os.path.join(root_dir, "stereo_calibration_data.npz"))
intrinsic_left = calib["K_left"]
distortion_left = calib["dist_left"]
intrinsic_right = calib["K_right"]
distortion_right = calib["dist_right"]
R1 = calib["R1"]
R2 = calib["R2"]
P1 = calib["P1"]
P2 = calib["P2"]
Q = calib["Q"]
img_size = (int(calib["img_size"][0]), int(calib["img_size"][1]))

fx = P1[0, 0]
B = abs(P2[0, 3] / P2[0, 0])
fB = abs(P2[0, 3])
print("图像尺寸 (宽, 高):", img_size)
print("校正后焦距 fx =", round(float(fx), 2), "px")
print("基线 B =", round(float(B), 2), "mm")

map_left_x, map_left_y = cv2.initUndistortRectifyMap(
    intrinsic_left, distortion_left, R1, P1, img_size, cv2.CV_32FC1)
map_right_x, map_right_y = cv2.initUndistortRectifyMap(
    intrinsic_right, distortion_right, R2, P2, img_size, cv2.CV_32FC1)

def fit_row_shift(gray_left_img, gray_right_img):
    sift = cv2.SIFT_create(nfeatures=8000)
    kp_left, des_left = sift.detectAndCompute(gray_left_img, None)
    kp_right, des_right = sift.detectAndCompute(gray_right_img, None)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_left, des_right, k=2)

    points_left = []
    points_right = []
    for first, second in pairs:
        if first.distance < 0.75 * second.distance:
            p_left = kp_left[first.queryIdx].pt
            p_right = kp_right[first.trainIdx].pt
            dy = p_left[1] - p_right[1]
            disp = p_left[0] - p_right[0]
            # 这组图的行差大约不到 15 px，视差从墙到手前大约 250 到 700
            if abs(dy) < 30 and disp > 200 and disp < 800:
                points_left.append(p_left)
                points_right.append(p_right)

    points_left = np.array(points_left, dtype=np.float64)
    points_right = np.array(points_right, dtype=np.float64)
    if len(points_left) < 30:
        return None

    x_left = points_left[:, 0]
    y_left = points_left[:, 1]
    x_right = points_right[:, 0]
    y_right = points_right[:, 1]

    A = np.zeros((len(points_left), 4), dtype=np.float64)
    A[:, 0] = -x_left
    A[:, 1] = x_right
    A[:, 2] = y_right
    A[:, 3] = 1
    coef, _, _, _ = np.linalg.lstsq(A, y_left, rcond=None)
    residual = np.abs(A @ coef - y_left)
    good = residual < 3
    coef, _, _, _ = np.linalg.lstsq(A[good], y_left[good], rcond=None)
    s, a, b, c = coef

    x0 = img_size[0] / 2
    M_left = np.zeros((2, 3), dtype=np.float32)
    M_left[0, 0] = 1
    M_left[1, 0] = s
    M_left[1, 1] = 1
    M_left[1, 2] = -s * x0

    M_right = np.zeros((2, 3), dtype=np.float32)
    M_right[0, 0] = 1
    M_right[1, 0] = a
    M_right[1, 1] = b
    M_right[1, 2] = c - s * x0

    dy_before = float(np.median(np.abs(y_left - y_right)))
    y_left_new = y_left[good] + s * (x_left[good] - x0)
    y_right_new = a * x_right[good] + b * y_right[good] + (c - s * x0)
    dy_after = float(np.median(np.abs(y_left_new - y_right_new)))
    return M_left, M_right, dy_before, dy_after

def write_ply(path, disp, mask, color_bgr):
    points_3d = cv2.reprojectImageTo3D(disp, Q)
    pts = points_3d[mask]
    bgr = color_bgr[mask]
    step = max(1, len(pts) // 80000)
    pts = pts[::step]
    bgr = bgr[::step]
    rgb = np.stack((bgr[:, 2], bgr[:, 1], bgr[:, 0]), axis=1)

    f = open(path, "w")
    f.write("ply\nformat ascii 1.0\n")
    f.write("element vertex %d\n" % len(pts))
    f.write("property float x\nproperty float y\nproperty float z\n")
    f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
    f.write("end_header\n")
    for i in range(len(pts)):
        x, y, z = pts[i]
        f.write("%.3f %.3f %.3f %d %d %d\n" % (x, y, z, rgb[i, 0], rgb[i, 1], rgb[i, 2]))
    f.close()
    print(path, "点数:", len(pts))

# 半分辨率上搜大约 100 到 360 px，对应原图大约 200 到 720 px
block_size = 7
small_w = img_size[0] // 2
small_h = img_size[1] // 2
min_disp_small = 6 * 16
num_disp_small = 16 * 16

for idx in range(1, 6):
    name = "%02d" % idx
    img_left = read_image(os.path.join(left_dir, "left" + name + ".bmp"))
    img_right = read_image(os.path.join(right_dir, "right" + name + ".bmp"))
    gray_raw = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    over = float((gray_raw >= 250).mean() * 100)

    rect_left = cv2.remap(img_left, map_left_x, map_left_y, cv2.INTER_LINEAR)
    rect_right = cv2.remap(img_right, map_right_x, map_right_y, cv2.INTER_LINEAR)
    gray_rect_left = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
    gray_rect_right = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
    fitted = fit_row_shift(gray_rect_left, gray_rect_right)
    if fitted is None:
        print(name, "匹配点太少")
        continue
    M_left, M_right, dy_before, dy_after = fitted

    aligned_left = cv2.warpAffine(rect_left, M_left, img_size)
    aligned_right = cv2.warpAffine(rect_right, M_right, img_size)
    gray_left = cv2.cvtColor(aligned_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(aligned_right, cv2.COLOR_BGR2GRAY)

    small_left = cv2.resize(gray_left, (small_w, small_h), interpolation=cv2.INTER_AREA)
    small_right = cv2.resize(gray_right, (small_w, small_h), interpolation=cv2.INTER_AREA)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp_small,
        numDisparities=num_disp_small,
        blockSize=block_size,
        P1=8 * 3 * block_size * block_size,
        P2=32 * 3 * block_size * block_size,
        uniquenessRatio=8,
        speckleWindowSize=120,
        speckleRange=2,
        disp12MaxDiff=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_HH
    )
    disp_small = sgbm.compute(small_left, small_right).astype(np.float32) / 16.0
    disp_small = cv2.medianBlur(disp_small, 5)
    disp = cv2.resize(disp_small, img_size, interpolation=cv2.INTER_NEAREST) * 2

    disp_min = min_disp_small * 2
    disp_max = (min_disp_small + num_disp_small) * 2
    valid = (disp > disp_min + 4) & (disp < disp_max - 4)
    depth = np.zeros(disp.shape, dtype=np.float32)
    depth[valid] = fB / disp[valid]
    valid = valid & (depth > 800) & (depth < 2500)

    near = valid & (depth < 1400)
    far = valid & (depth > 1600)
    z_near = 0
    z_far = 0
    if near.any():
        z_near = float(np.median(depth[near]))
    if far.any():
        z_far = float(np.median(depth[far]))
    print(name, "过曝", round(over, 2), "%",
          "行差", round(dy_before, 2), "->", round(dy_after, 2),
          "近处", round(z_near, 1), "mm",
          "墙", round(z_far, 1), "mm",
          "有效像素", int(valid.sum()))

    vis = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        z0 = np.percentile(depth[valid], 5)
        z1 = np.percentile(depth[valid], 95)
        value = 1.0 - (depth[valid] - z0) / (z1 - z0)
        value[value < 0] = 0
        value[value > 1] = 1
        vis[valid] = (value * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    depth_color[valid == False] = 0
    save_image(os.path.join(output_dir, "2_depth_" + name + ".png"), depth_color)

    # 02 是树叶，04 是耳机，这两对以前形状最完整
    if name == "02" or name == "04":
        write_ply(os.path.join(output_dir, "pair" + name + ".ply"), disp, near, aligned_left)
