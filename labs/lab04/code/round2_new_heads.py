import os
import cv2
import numpy as np

# 补拍的 9 对头骨。标定沿用 calib_depth.py 的 stereo_calibration_data_new.npz。

# 1. 路径
# 左文件夹写的是「左脸 / 右脸」，右文件夹写成「左面 / 右面」，正面两边同名。
root_dir = os.path.dirname(os.path.abspath(__file__))
photo_dir = os.path.join(os.path.dirname(root_dir), "lab4 photos++")
left_new_dir = os.path.join(photo_dir, "lab4_left", "left-head（new）")
right_new_dir = os.path.join(photo_dir, "lab4_right", "right_head(new)")
depth_dir = os.path.join(root_dir, "calib_depth_results_new")
cloud_dir = os.path.join(root_dir, "color_pointcloud_results_new")
os.makedirs(depth_dir, exist_ok=True)
os.makedirs(cloud_dir, exist_ok=True)

calib_data = np.load(os.path.join(root_dir, "stereo_calibration_data_new.npz"))
intrinsic_matrix_left = calib_data["K_left"]
distortion_left = calib_data["dist_left"]
intrinsic_matrix_right = calib_data["K_right"]
distortion_right = calib_data["dist_right"]
R = calib_data["R"]
T = calib_data["T"]
R1 = calib_data["R1"]
R2 = calib_data["R2"]
P1 = calib_data["P1"]
P2 = calib_data["P2"]
Q = calib_data["Q"]
img_size = (int(calib_data["img_size"][0]), int(calib_data["img_size"][1]))

map1_x, map1_y = cv2.initUndistortRectifyMap(
    intrinsic_matrix_left, distortion_left, R1, P1, img_size, cv2.CV_32FC1)
map2_x, map2_y = cv2.initUndistortRectifyMap(
    intrinsic_matrix_right, distortion_right, R2, P2, img_size, cv2.CV_32FC1)
fB = abs(float(P2[0, 3]))

# 每一行：结果名字，左图文件，右图文件
head_pairs = [
    ("正面1", "正面1.bmp", "正面1.bmp"),
    ("正面2", "正面2.bmp", "正面2.bmp"),
    ("正面3", "正面3.bmp", "正面3.bmp"),
    ("左脸1", "左脸1.bmp", "左面1.bmp"),
    ("左脸2", "左脸2.bmp", "左面2.bmp"),
    ("左脸3", "左脸3.bmp", "左面3.bmp"),
    ("右脸1", "右脸1.bmp", "右面1.bmp"),
    ("右脸2", "右脸2.bmp", "右面2.bmp"),
    ("右脸3", "右脸3.bmp", "右面3.bmp"),
]


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def save_image(path, img):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img)[1].tofile(path)


def disparity_center(rect_l, rect_r):
    # 这 9 张和 head1 不是同一次摆放，视差中心不能写死 414。
    # 校正后对应点应在同一行，竖直差超过 8 px 的匹配丢掉。
    # SIFT 在 0.5 倍图上做，坐标乘 2 才是原图视差。点太少就仍用 414。
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
    small_l = cv2.resize(gray_l, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    small_r = cv2.resize(gray_r, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    sift = cv2.SIFT_create(nfeatures=4000)
    keypoints_l, descriptors_l = sift.detectAndCompute(small_l, None)
    keypoints_r, descriptors_r = sift.detectAndCompute(small_r, None)
    if descriptors_l is None or descriptors_r is None or len(descriptors_l) < 2 or len(descriptors_r) < 2:
        return 414.0, 0

    knn_matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors_l, descriptors_r, k=2)
    good_matches = []
    for first_match, second_match in knn_matches:
        if first_match.distance < 0.75 * second_match.distance:
            good_matches.append(first_match)
    if len(good_matches) < 8:
        return 414.0, len(good_matches)

    pts_l = np.float32([keypoints_l[m.queryIdx].pt for m in good_matches])
    pts_r = np.float32([keypoints_r[m.trainIdx].pt for m in good_matches])
    disparity_x = (pts_l[:, 0] - pts_r[:, 0]) * 2.0
    disparity_y = (pts_l[:, 1] - pts_r[:, 1]) * 2.0
    keep = (np.abs(disparity_y) < 8.0) & (disparity_x > 80.0) & (disparity_x < 1400.0)
    kept_count = int(keep.sum())
    if kept_count < 8:
        return 414.0, kept_count
    return float(np.median(disparity_x[keep])), kept_count


def compute_depth(rect_l, rect_r, center_disp, block_size):
    # 流程和 calib_depth.py 的 Task 2 相同。深度门限放宽到 400~2500 mm，补拍的头骨大约 1.3 m。
    scale = 0.5
    small_size = (int(img_size[0] * scale), int(img_size[1] * scale))
    small_l = cv2.resize(rect_l, small_size, interpolation=cv2.INTER_AREA)
    small_r = cv2.resize(rect_r, small_size, interpolation=cv2.INTER_AREA)
    small_l = cv2.bilateralFilter(small_l, 5, 30, 30)
    small_r = cv2.bilateralFilter(small_r, 5, 30, 30)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_l_eq = clahe.apply(cv2.cvtColor(small_l, cv2.COLOR_BGR2GRAY))
    gray_r_eq = clahe.apply(cv2.cvtColor(small_r, cv2.COLOR_BGR2GRAY))
    match_l = cv2.merge([small_l[:, :, 0], small_l[:, :, 1], gray_l_eq])
    match_r = cv2.merge([small_r[:, :, 0], small_r[:, :, 1], gray_r_eq])

    min_disp_s = int(center_disp * scale) - 160
    min_disp_s = max(16, (min_disp_s // 16) * 16)
    num_disp_s = 320
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp_s,
        numDisparities=num_disp_s,
        blockSize=block_size,
        P1=8 * 3 * (block_size ** 2),
        P2=32 * 3 * (block_size ** 2),
        uniquenessRatio=8,
        speckleWindowSize=120,
        speckleRange=2,
        disp12MaxDiff=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    disp_s = stereo.compute(match_l, match_r).astype(np.float32) / 16.0
    disp_s = cv2.medianBlur(disp_s, 5)
    disp = cv2.resize(disp_s, img_size, interpolation=cv2.INTER_NEAREST) / scale

    x_crop = int(max(center_disp, 80) * 0.85)
    valid_mask = (disp > min_disp_s / scale + 4) & (disp < (min_disp_s + num_disp_s - 4) / scale)
    valid_mask[:, :x_crop] = False
    depth_map = np.zeros(disp.shape, np.float32)
    depth_map[valid_mask] = fB / disp[valid_mask]
    valid_mask = valid_mask & (depth_map > 400.0) & (depth_map < 2500.0)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(valid_mask.astype(np.uint8), 8)
    if num_labels > 1:
        keep_label = np.zeros(num_labels, dtype=bool)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= 800:
                keep_label[label_id] = True
        valid_mask = keep_label[labels]
    return disp, depth_map, valid_mask, x_crop


def depth_to_color(depth_map, valid_mask, x_crop):
    depth_gray = np.zeros(depth_map.shape, np.uint8)
    if valid_mask.any():
        z_near = np.percentile(depth_map[valid_mask], 5)
        z_far = np.percentile(depth_map[valid_mask], 95)
        scaled = (depth_map[valid_mask] - z_near) / max(z_far - z_near, 1.0)
        depth_gray[valid_mask] = ((1.0 - np.clip(scaled, 0.0, 1.0)) * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_gray[:, x_crop:], cv2.COLORMAP_JET)
    depth_color[~valid_mask[:, x_crop:]] = 0
    return depth_color


def save_ply(path, scene_pts, scene_rgb):
    # 左光心在原点，红色。右光心是 R1 @ (-R.T @ T)，绿色。只画棱，不填面。
    camera_center_left = np.zeros(3)
    camera_center_right = (R1 @ (-R.T @ T)).ravel()
    centers = [camera_center_left, camera_center_right]
    rotations = [R1, R1 @ R.T]
    colors = [(255, 40, 40), (40, 220, 40)]

    all_pts = [scene_pts]
    all_rgb = [scene_rgb]
    for camera_id in range(2):
        corners = np.array([
            [-55, -55, 100],
            [55, -55, 100],
            [55, 55, 100],
            [-55, 55, 100],
        ], np.float64)
        pts_list = [np.zeros((1, 3))]
        t_values = np.linspace(0, 1, 40)[:, None]
        for corner in corners:
            pts_list.append(t_values * corner)
        for edge_id in range(4):
            start_corner = corners[edge_id]
            end_corner = corners[(edge_id + 1) % 4]
            pts_list.append((1 - t_values) * start_corner + t_values * end_corner)
        local_pts = np.vstack(pts_list)
        world_pts = (rotations[camera_id] @ local_pts.T).T + centers[camera_id]
        all_pts.append(world_pts)
        all_rgb.append(np.tile(np.array(colors[camera_id], np.uint8), (len(world_pts), 1)))

    vertices = np.vstack(all_pts)
    vertex_colors = np.vstack(all_rgb)
    with open(path, "w", encoding="ascii") as ply_file:
        ply_file.write("ply\nformat ascii 1.0\n")
        ply_file.write("element vertex %d\n" % len(vertices))
        ply_file.write("property float x\nproperty float y\nproperty float z\n")
        ply_file.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        ply_file.write("end_header\n")
        np.savetxt(ply_file, np.hstack([vertices, vertex_colors]), fmt="%.4f %.4f %.4f %d %d %d")


# 2. 九对都做校正、匹配、深度图和点云
summary_lines = []
for pair_name, left_file, right_file in head_pairs:
    img_l = read_image(os.path.join(left_new_dir, left_file))
    img_r = read_image(os.path.join(right_new_dir, right_file))
    if img_l is None or img_r is None:
        print("读图失败:", pair_name)
        continue

    rect_l = cv2.remap(img_l, map1_x, map1_y, cv2.INTER_LINEAR)
    rect_r = cv2.remap(img_r, map2_x, map2_y, cv2.INTER_LINEAR)
    center_disp, match_count = disparity_center(rect_l, rect_r)
    disp, depth_map, valid_mask, x_crop = compute_depth(rect_l, rect_r, center_disp, 7)

    if x_crop < valid_mask.shape[1]:
        valid_ratio = valid_mask[:, x_crop:].mean()
    else:
        valid_ratio = 0.0
    if valid_mask.any():
        median_disp = float(np.median(disp[valid_mask]))
        median_depth = float(np.median(depth_map[valid_mask]))
    else:
        median_disp = 0.0
        median_depth = 0.0
    summary = "%s: 视差中心 %.0f px (%d 个匹配), 有效率 %.2f%%, 视差 %.0f px, 深度 %.0f mm" % (
        pair_name, center_disp, match_count, valid_ratio * 100.0, median_disp, median_depth)
    print(summary)
    summary_lines.append(summary)

    epipolar_canvas = np.hstack([rect_l, rect_r])
    for y in range(0, epipolar_canvas.shape[0], 120):
        cv2.line(epipolar_canvas, (0, y), (epipolar_canvas.shape[1], y), (0, 255, 0), 2)
    epipolar_canvas = cv2.resize(epipolar_canvas, None, fx=0.35, fy=0.35)
    save_image(os.path.join(depth_dir, "2_epipolar_%s.png" % pair_name), epipolar_canvas)
    save_image(os.path.join(depth_dir, "3_left_overlap_%s.png" % pair_name), rect_l[:, x_crop:])
    save_image(os.path.join(depth_dir, "3_depth_%s_bs07.png" % pair_name), depth_to_color(depth_map, valid_mask, x_crop))

    # 9 对都写 ply。点太少就不写；超过 20 万随机留下 20 万。
    if int(valid_mask.sum()) > 1000:
        ys, xs = np.where(valid_mask)
        if len(xs) > 200000:
            chosen = np.random.default_rng(0).choice(len(xs), 200000, replace=False)
            ys = ys[chosen]
            xs = xs[chosen]
        scene_pts = cv2.reprojectImageTo3D(disp, Q)[ys, xs]
        scene_rgb = rect_l[ys, xs][:, ::-1]
        ply_path = os.path.join(cloud_dir, "pointcloud_%s_with_cameras.ply" % pair_name)
        save_ply(ply_path, scene_pts, scene_rgb)
        print("点云已保存:", ply_path, "点数", len(scene_pts))

summary_path = os.path.join(depth_dir, "new_head_summary.txt")
with open(summary_path, "w", encoding="utf-8") as summary_file:
    summary_file.write("\n".join(summary_lines))
print("统计已写入:", summary_path)
