import os
import cv2
import numpy as np

# Task 3. 消除左右相机的颜色差，并导出带两个相机的彩色点云

# 3.1 读 Task 1 存好的标定。几何参数不再重算。
root_dir = os.path.dirname(os.path.abspath(__file__))
photo_dir = os.path.join(os.path.dirname(root_dir), "lab4 photos++")
left_dir = os.path.join(photo_dir, "lab4_left")
right_dir = os.path.join(photo_dir, "lab4_right")
output_dir = os.path.join(root_dir, "color_pointcloud_results_new")
os.makedirs(output_dir, exist_ok=True)

calib_file = os.path.join(root_dir, "stereo_calibration_data_new.npz")
if not os.path.exists(calib_file):
    print("没有找到 stereo_calibration_data_new.npz，先运行 calib_depth.py")
    raise SystemExit(1)

calib_data = np.load(calib_file)
intrinsic_matrix_left = calib_data["K_left"]
distortion_left = calib_data["dist_left"]
intrinsic_matrix_right = calib_data["K_right"]
distortion_right = calib_data["dist_right"]

R = calib_data["R"] # 右相机相对于左相机的旋转矩阵
T = calib_data["T"] # 右相机相对于左相机的平移矩阵

R1 = calib_data["R1"] # 左相机相对于校正坐标系的旋转矩阵
R2 = calib_data["R2"] # 右相机相对于校正坐标系的旋转矩阵
P1 = calib_data["P1"] # 左相机相对于校正坐标系的投影矩阵
P2 = calib_data["P2"] # 右相机相对于校正坐标系的投影矩阵
Q = calib_data["Q"] # 视差图的深度映射矩阵
img_size = (int(calib_data["img_size"][0]), int(calib_data["img_size"][1]))

# 和 Task 1 同一张查找表。校正图上的像素到原图取颜色。
map1_x, map1_y = cv2.initUndistortRectifyMap(
    intrinsic_matrix_left, distortion_left, R1, P1, img_size, cv2.CV_32FC1)
map2_x, map2_y = cv2.initUndistortRectifyMap(
    intrinsic_matrix_right, distortion_right, R2, P2, img_size, cv2.CV_32FC1)
# P2[0, 3] 的绝对值是 f*B，深度 Z = f*B / 视差
fB = abs(float(P2[0, 3]))


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def save_image(path, img):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img)[1].tofile(path)


# 3.2 用两对色轮求颜色变换

# 创建 SIFT 特征检测器对象，最多保留响应值最大的 6000 个 SIFT 关键点
# SIFT：尺度不变特征变换，提取图像局部特征点，具备尺度、旋转不变性
sift = cv2.SIFT_create(nfeatures=6000)
color_pairs = [("colors1.bmp", "color04.bmp"), ("colors2.bmp", "color05.bmp")]
color_matrices = [] # 颜色校正矩阵列表

print("求解颜色校正矩阵")

for left_file, right_file in color_pairs:
    img_l = read_image(os.path.join(left_dir, left_file))
    img_r = read_image(os.path.join(right_dir, right_file))
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    # 在左右色轮的灰度图上找“长得像的点”，并给每个左图点找出两个最像的右图点
    # keypoints 是特征点的位置，色轮上的格子交界、文字边缘这类局部变化大的地方会被选出来，前面 SIFT_create(nfeatures=6000) 限制最多 6000 个
    # descriptors 是每个点的描述子，一个 128 维向量，记的是这个点周围的纹理特征
    keypoints_l, descriptors_l = sift.detectAndCompute(gray_l, None)
    keypoints_r, descriptors_r = sift.detectAndCompute(gray_r, None)

    # 把左图每个描述子和右图所有描述子做欧氏距离比较
    # k=2 表示每个左图点保留距离最近和次近的两个右图点，所以 knn_matches 里每个元素是一对 (first_match, second_match)
    knn_matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors_l, descriptors_r, k=2)
    good_matches = []

    for first_match, second_match in knn_matches:
        # 最近的匹配要明显好于第二近，才留下来
        if first_match.distance < 0.75 * second_match.distance:
            good_matches.append(first_match)

    # 把右图 img_r 对齐变换到左图 img_l 的坐标系
    # 提取左图匹配点坐标 pts_l 和右图对应的匹配点坐标 pts_r
    # 两个点集 pts_l 和 pts_r 是同一个物点的不同视角
    pts_l = np.float32([keypoints_l[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_r = np.float32([keypoints_r[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # 求解单应矩阵 H：满足 pts_l = H @ pts_r
    # H 变换的是坐标，色轮近似一个平面，左右相机看它的位置不同
    '''
    极线校正之后，同一个物点在左右图里只保证同一行，横坐标仍差一个视差，色轮大约差 320 像素
    左图 (v, u) 和右图 (v, u) 仍然不是同一块颜色，所以不能直接拿这两个像素去拟合 M
    '''
    # findHomography(pts_r, pts_l) 求的是把右图点变到左图点的 H
    # RANSAC 会丢掉对不齐的匹配，3.0 是允许的像素误差
    # warpPerspective 按 H 把整张右图扭过来，扭完以后，同一块色块在 warped_r 和 img_l 上才是同一个像素
    H, _ = cv2.findHomography(pts_r, pts_l, cv2.RANSAC, 3.0) # 求H
    warped_r = cv2.warpPerspective(img_r, H, img_size) # 用H把右图扭过来

    # 黑边、太暗和接近饱和的像素不拿来拟合
    valid_px = (warped_r > 0).any(axis=2) & (gray_l > 25) & (gray_l < 250)
    ys, xs = np.where(valid_px)
    rng = np.random.default_rng(0)
    sample_count = min(100000, len(xs))
    sample_idx = rng.choice(len(xs), size=sample_count, replace=False)

    right_colors = warped_r[ys[sample_idx], xs[sample_idx]].astype(np.float64)
    left_colors = img_l[ys[sample_idx], xs[sample_idx]].astype(np.float64)
    ones = np.ones((sample_count, 1))
    A = np.hstack([right_colors, ones])

    # 先拟合一次，去掉残差特别大的点（屏幕反光），再拟合一次
    '''
    M 只改颜色、不改位置
    它要求输入的一对 [B,G,R] 已经来自同一块色块
    位置没对齐就做最小二乘，拟合的是两块不同颜色的关系
    '''
    M, _, _, _ = np.linalg.lstsq(A, left_colors, rcond=None)
    residual = np.linalg.norm(A @ M - left_colors, axis=1)
    inliers = residual < 2.5 * np.median(residual)
    M, _, _, _ = np.linalg.lstsq(A[inliers], left_colors[inliers], rcond=None)

    mae_before = np.mean(np.abs(A[inliers, :3] - left_colors[inliers]))
    mae_after = np.mean(np.abs(A[inliers] @ M - left_colors[inliers]))
    color_matrices.append(M)
    print(left_file, right_file, "校正前 MAE", round(mae_before, 2), "校正后 MAE", round(mae_after, 2))

M_color = np.mean(color_matrices, axis=0)
print("平均颜色矩阵 M_color:\n", np.round(M_color, 4))


def apply_color_matrix(img_bgr, M):
    # 右图每个像素 [B, G, R, 1] 乘 M，得到对齐到左相机的颜色
    height, width = img_bgr.shape[:2]
    pixels = img_bgr.reshape(-1, 3).astype(np.float64)
    ones = np.ones((pixels.shape[0], 1))
    corrected = np.hstack([pixels, ones]) @ M
    corrected = np.clip(corrected, 0, 255).reshape(height, width, 3).astype(np.uint8)
    return corrected


# 左图 | 原始右图 | 校正后的右图
sample_l = read_image(os.path.join(left_dir, "colors1.bmp"))
sample_r = read_image(os.path.join(right_dir, "color04.bmp"))
sample_r_corr = apply_color_matrix(sample_r, M_color)
# 2592 / 4 = 648（宽）
# 1944 / 4 = 486（高）
color_compare = np.hstack([
    cv2.resize(sample_l, (648, 486)),
    cv2.resize(sample_r, (648, 486)),
    cv2.resize(sample_r_corr, (648, 486)),
])
save_image(os.path.join(output_dir, "1_color_correction_compare.png"), color_compare)


# 3.3 在点云里画出两个相机

# 相机中心坐标，这里是虚拟相机的校正坐标系
camera_center_left = np.zeros(3, dtype=np.float64)
camera_center_right = (R1 @ (-R.T @ T)).ravel() # 右相机中心在虚拟坐标系下的坐标


def camera_edge_points(center, rotation, depth=100.0, half_w=55.0):
    # 相机自己的坐标系：光心在原点，成像面四个角在 z = depth
    corners = np.array([
        [-half_w, -half_w, depth],
        [half_w, -half_w, depth],
        [half_w, half_w, depth],
        [-half_w, half_w, depth],
    ], dtype=np.float64)
    pts_list = [np.zeros((1, 3), dtype=np.float64)]
    t_vals = np.linspace(0.0, 1.0, 80)[:, None]
    # 四条侧棱
    for corner in corners:
        pts_list.append(t_vals * corner)
    # 底面四条边
    for i in range(4):
        c1 = corners[i]
        c2 = corners[(i + 1) % 4]
        pts_list.append((1.0 - t_vals) * c1 + t_vals * c2)
    local_pts = np.vstack(pts_list)
    world_pts = (rotation @ local_pts.T).T + center.reshape(1, 3)
    return world_pts


def save_ply(filepath, scene_pts, scene_rgb):
    # 左相机红色，右相机绿色，和场景点写进同一个 ply
    cam_l_pts = camera_edge_points(camera_center_left, R1)
    cam_r_pts = camera_edge_points(camera_center_right, R1 @ R.T)
    cam_l_rgb = np.tile(np.array([[255, 40, 40]], dtype=np.uint8), (len(cam_l_pts), 1))
    cam_r_rgb = np.tile(np.array([[40, 220, 40]], dtype=np.uint8), (len(cam_r_pts), 1))

    all_pts = np.vstack([scene_pts, cam_l_pts, cam_r_pts])
    all_rgb = np.vstack([scene_rgb, cam_l_rgb, cam_r_rgb])
    with open(filepath, "w", encoding="ascii") as ply_file:
        ply_file.write("ply\nformat ascii 1.0\n")
        ply_file.write("element vertex %d\n" % len(all_pts))
        ply_file.write("property float x\nproperty float y\nproperty float z\n")
        ply_file.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        ply_file.write("end_header\n")
        np.savetxt(ply_file, np.hstack([all_pts, all_rgb]), fmt="%.4f %.4f %.4f %d %d %d")

# 把深度图 depth_map 转成 Jet 伪彩色图
# 深度图上越近的地方颜色越深，越远的地方颜色越浅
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


# 3.4 颜色校正前、后各匹配一次。点云用校正后的视差，颜色取左右对应点的平均。
# 视差中心和 calib_depth.py 一样：色轮 320 px，头骨 414 px。窗口固定用 9。
scenes = [
    ("colorwheel", "colors1.bmp", "color04.bmp", 320),
    ("skull", "head1.bmp", "head01.bmp", 414),
]


def match_disparity(rect_l, rect_r, center_disp, block_size=9):
    # 直接用 BGR 三通道做 SGBM，右图颜色变了，匹配代价会跟着变
    scale = 0.5
    small_size = (int(img_size[0] * scale), int(img_size[1] * scale))
    small_l = cv2.resize(rect_l, small_size, interpolation=cv2.INTER_AREA)
    small_r = cv2.resize(rect_r, small_size, interpolation=cv2.INTER_AREA)
    small_l = cv2.bilateralFilter(small_l, 5, 30, 30)
    small_r = cv2.bilateralFilter(small_r, 5, 30, 30)

    min_disp_s = int(center_disp * scale) - 128
    min_disp_s = max(32, (min_disp_s // 16) * 16)
    num_disp_s = 256

    # SGBM
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp_s,
        numDisparities=num_disp_s,
        blockSize=block_size,
        P1=8 * 3 * (block_size ** 2),
        P2=32 * 3 * (block_size ** 2),
        uniquenessRatio=7,
        speckleWindowSize=150,
        speckleRange=2,
        disp12MaxDiff=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    disp_s = sgbm.compute(small_l, small_r).astype(np.float32) / 16.0
    disp_s = cv2.medianBlur(disp_s, 5)
    disp = cv2.resize(disp_s, img_size, interpolation=cv2.INTER_NEAREST) / scale

    # 去掉贴在搜索两端的视差，以及左图左侧没有重叠的区域
    x_crop = int(center_disp * 0.90)
    valid_mask = (disp > min_disp_s / scale + 4) & (disp < (min_disp_s + num_disp_s - 4) / scale)
    valid_mask[:, :x_crop] = False
    depth_map = np.zeros(disp.shape, np.float32)
    depth_map[valid_mask] = fB / disp[valid_mask]
    # 色轮和 head1 大约在 1.2~1.7 m
    valid_mask = valid_mask & (depth_map > 1000.0) & (depth_map < 2200.0)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(valid_mask.astype(np.uint8), 8)
    if num_labels > 1:
        keep_label = np.zeros(num_labels, dtype=bool)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= 800:
                keep_label[label_id] = True
        valid_mask = keep_label[labels]
    return disp, depth_map, valid_mask, x_crop


print("颜色校正前后的匹配")
for scene_name, left_file, right_file, center_disp in scenes:

    # 读取左右图，并进行极线校正
    img_l = read_image(os.path.join(left_dir, left_file))
    img_r = read_image(os.path.join(right_dir, right_file))
    rect_l = cv2.remap(img_l, map1_x, map1_y, cv2.INTER_LINEAR)
    rect_r = cv2.remap(img_r, map2_x, map2_y, cv2.INTER_LINEAR)
    rect_r_cal = apply_color_matrix(rect_r, M_color)

    # 计算视差、深度、有效掩码
    disp_raw, depth_raw, valid_raw, x_crop = match_disparity(rect_l, rect_r, center_disp)
    disp_cal, depth_cal, valid_cal, _ = match_disparity(rect_l, rect_r_cal, center_disp)

    ratio_raw = valid_raw[:, x_crop:].mean()
    ratio_cal = valid_cal[:, x_crop:].mean()
    if valid_raw.any():
        median_disp_raw = float(np.median(disp_raw[valid_raw]))
        median_z_raw = float(np.median(depth_raw[valid_raw]))
    else:
        median_disp_raw = 0.0
        median_z_raw = 0.0
    if valid_cal.any():
        median_disp_cal = float(np.median(disp_cal[valid_cal]))
        median_z_cal = float(np.median(depth_cal[valid_cal]))
    else:
        median_disp_cal = 0.0
        median_z_cal = 0.0
    print(scene_name)
    print("  校正前 有效率 %.2f%%  视差 %.1f px  深度 %.1f mm" % (ratio_raw * 100, median_disp_raw, median_z_raw))
    print("  校正后 有效率 %.2f%%  视差 %.1f px  深度 %.1f mm" % (ratio_cal * 100, median_disp_cal, median_z_cal))

    compare_depth = np.hstack([
        depth_to_color(depth_raw, valid_raw, x_crop),
        depth_to_color(depth_cal, valid_cal, x_crop),
    ])
    save_image(os.path.join(output_dir, "2_matching_before_vs_after_color_%s.png" % scene_name), compare_depth)

    # 点的位置用校正后的视差，颜色取左图和右图对应点各一半。
    # 右图对应点的横坐标是 u - d，行号不变。
    ys, xs = np.where(valid_cal)
    xs_right = np.round(xs - disp_cal[ys, xs]).astype(np.int32)
    xs_right = np.clip(xs_right, 0, img_size[0] - 1)

    # 左右颜色平均融合
    bgr_l = rect_l[ys, xs].astype(np.float32)
    bgr_r = rect_r_cal[ys, xs_right].astype(np.float32)
    bgr_fused = np.clip(0.5 * bgr_l + 0.5 * bgr_r, 0, 255).astype(np.uint8)
    rgb_fused = bgr_fused[:, ::-1]

    points_3d = cv2.reprojectImageTo3D(disp_cal, Q)[valid_cal] # 用视差图 disp_cal 和 Q 矩阵重投影得到 3D 点云

    if len(points_3d) > 200000:
        chosen = np.random.default_rng(42).choice(len(points_3d), size=200000, replace=False)
        points_3d = points_3d[chosen]
        rgb_fused = rgb_fused[chosen]

    ply_path = os.path.join(output_dir, "pointcloud_%s_with_cameras.ply" % scene_name)
    save_ply(ply_path, points_3d, rgb_fused)
    print("点云已保存:", ply_path, "点数", len(points_3d))

print("Task 3 完成，结果在", output_dir)
