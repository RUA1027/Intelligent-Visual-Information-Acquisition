import os
import cv2
import numpy as np

# Task 1. 双目相机标定与极线校正 (Stereo Calibration & Rectification)

# 1.1 路径与棋盘格参数设置
root_dir = os.path.dirname(os.path.abspath(__file__))
# 新采集的图在 lab4 photos++，左右文件夹是 lab4_left / lab4_right
# 旧目录 Lab4 Photos 不动。结果写到新文件夹，避免盖掉上次旧图的输出
photo_dir = os.path.join(os.path.dirname(root_dir), "lab4 photos++")
left_dir = os.path.join(photo_dir, "lab4_left")
right_dir = os.path.join(photo_dir, "lab4_right")
output_dir = os.path.join(root_dir, "calib_depth_results_new")
os.makedirs(output_dir, exist_ok=True)

# 新棋盘方格边长是 20.0 mm，旧棋盘的是 17.0 mm
pattern_size = (11, 8)
# square_size = 17.0
square_size = 20.0

# 构造棋盘格在世界坐标系下的 3D 坐标 (令棋盘平面为 Z=0)
obj_world_3D = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
obj_world_3D[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
obj_world_3D *= square_size


def read_image(path):
    # 路径中包含中文文件夹名，使用 np.fromfile 配合 imdecode 读取
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def save_image(path, img):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img)[1].tofile(path)


def order_chessboard_corners(corners, size=(11, 8)):
    pts = corners.reshape(size[1], size[0], 2) # 按 (行, 列) 排开，11×8 时是 (8, 11, 2)
    for k in range(4):
        rot_pts = np.rot90(pts, k, axes=(0, 1)) # 将 pts 旋转 k 次，axes=(0, 1) 表示在行和列上旋转

        # 计算行方向 x 的差值
        dx_row = rot_pts[:, -1, 0].mean() - rot_pts[:, 0, 0].mean()
        # 计算列方向 y 的差值
        dy_col = rot_pts[-1, :, 1].mean() - rot_pts[0, :, 1].mean()
        # 计算列方向 x 的差值
        dx_col = rot_pts[-1, :, 0].mean() - rot_pts[0, :, 0].mean()

        # 如果 dx_row 大于 0，说明沿这一行往右走时，图像上的 x 在变大，也就是这一行确实从左排到右
        # 如果 dy_col 大于 0，说明沿这一列往下走时，图像上的 y 在变大，也就是这一列确实从上排到下
        # 如果 abs(dx_row) > abs(dx_col)，说明这一行的 x 变化比这一列的 x 变化更大，也就是这一行确实从左排到右
        if dx_row > 0 and dy_col > 0 and abs(dx_row) > abs(dx_col):
            return np.ascontiguousarray(rot_pts.reshape(-1, 1, 2), dtype=np.float32) # 将 rot_pts 转换为连续的数组
    return corners


# 1.2 读取标定图像并提取亚像素角点
# 新目录里 1~12 号都能检出 11×8，但每 3 张是同一个姿态的连拍，角点位置几乎重合
# 四个姿态各留一张：正面 2、向一侧转的 5、向另一侧转的 8、手持靠近的 12
calib_indices = [2, 5, 8, 12]

obj_3D_points = []
left_2D_points = []
right_2D_points = []
img_size = None

# 50次迭代，误差阈值为 0.001
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)

# CALIB_CB_ADAPTIVE_THRESH：按局部亮度决定黑白分界
# CALIB_CB_NORMALIZE_IMAGE：检测前先把灰度拉到相近的范围，减轻曝光偏暗或偏亮的影响
# CALIB_CB_FAST_CHECK：快速判断图里像不像有棋盘
cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK

for idx in calib_indices:
    # 左图是 2.bmp 这种不补零的名字，右图是 right02.bmp
    left_path = os.path.join(left_dir, f"{idx}.bmp")
    right_path = os.path.join(right_dir, f"right{idx:02d}.bmp")

    img_l = read_image(left_path)
    img_r = read_image(right_path)
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    if img_size is None:
        img_size = (gray_l.shape[1], gray_l.shape[0])

    # 先在 0.5 倍缩放图上做角点初定位，再映射回原图尺寸做 cornerSubPix 亚像素细化
    small_l = cv2.resize(gray_l, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    small_r = cv2.resize(gray_r, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    # interpolation=cv2.INTER_AREA 是 OpenCV 缩放图像时的插值方式参数
    # 原理：取目标像素对应原图区域的像素平均值

    ret_l, corners_l = cv2.findChessboardCorners(small_l, pattern_size, cb_flags)
    ret_r, corners_r = cv2.findChessboardCorners(small_r, pattern_size, cb_flags)

    # 某一侧失败时，只对那一侧改用 findChessboardCornersSB 算法
    # 这是另一种棋盘检测算法，对光照不均、棋盘略微模糊的图往往更容易成功
    # 左右两张图各自判断，一张成功就不用再检测第二次
    if not ret_l:
        ret_l, corners_l = cv2.findChessboardCornersSB(small_l, pattern_size, None)
    if not ret_r:
        ret_r, corners_r = cv2.findChessboardCornersSB(small_r, pattern_size, None)

    if ret_l and ret_r:
        # 先分别在左右图像上找点
        corners_l = cv2.cornerSubPix(gray_l, corners_l * 2.0, (11, 11), (-1, -1), criteria)
        corners_r = cv2.cornerSubPix(gray_r, corners_r * 2.0, (11, 11), (-1, -1), criteria)

        # 再强制固定排序，确保左图和右图的第 i 个角点严格对应空间中的同一个物理角点
        corners_l = order_chessboard_corners(corners_l, pattern_size)
        corners_r = order_chessboard_corners(corners_r, pattern_size)

        obj_3D_points.append(obj_world_3D)
        left_2D_points.append(corners_l)
        right_2D_points.append(corners_r)
        print(f"成功提取角点: {idx}.bmp & right{idx:02d}.bmp")

    # 保存第一对标定图的角点检测效果，用于报告展示
    if idx == calib_indices[0] and ret_l and ret_r:
        vis_l = cv2.drawChessboardCorners(img_l.copy(), pattern_size, corners_l, True)
        vis_r = cv2.drawChessboardCorners(img_r.copy(), pattern_size, corners_r, True)
        corners_pair = cv2.resize(np.hstack([vis_l, vis_r]), None, fx=0.35, fy=0.35)
        save_image(os.path.join(output_dir, "1_chessboard_corners_pair02.png"), corners_pair)

if len(obj_3D_points) != len(calib_indices):
    print("有标定对没有检出角点，停止")
    raise SystemExit(1)


# 1.3 单目标定与双目联合标定

# 只优化 k1（径向一阶畸变），k2、k3、p1、p2 全部固定为 0
'''
新旧棋盘都是集中在画面中部：内角点大约在 x=1120~1710、y=690~1100，没有铺到四个角
高阶畸变主要体现在远离光心的位置，中部角点几乎看不出 k2、k3 和切向畸变
'''
calib_flags = cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST

# 对左相机进行单目标定，忽略R和T
rms_l, intrinsic_matrix_left, distortion_left, _, _ = cv2.calibrateCamera(
    obj_3D_points, left_2D_points, img_size, None, None, flags=calib_flags
)
# 对右相机进行单目标定，忽略R和T
rms_r, intrinsic_matrix_right, distortion_right, _, _ = cv2.calibrateCamera(
    obj_3D_points, right_2D_points, img_size, None, None, flags=calib_flags
)

# 设定左右相机的立体联合标定标准
stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

# E: 本质矩阵，只包含这对旋转和平移，校正过内参后的对应点满足 x_rightᵀ · E · x_left = 0
# F: 基础矩阵，是 E 再乘上左右内参后的像素坐标版本，原图像素满足 p_rightᵀ · F · p_left = 0，对应点因此落在一条极线上
# R, T: 左右相机之间的旋转矩阵和平移向量，把左相机坐标系中的点变到右相机坐标系，X_right = R X_left + T，T 的长度就是基线
'''
参数详细推导过程：

单相机里：X_left = R_left X_world + t_left，X_right = R_right X_world + t_right
解出 X_world 再代入，得到 X_right = R X_left + T，其中 R = R_right R_leftᵀ，T = t_right - R t_left
R 是右相机相对于左相机的旋转，T 是从左光心指向右光心的向量，T 的单位仍是毫米，||T|| 就是基线长度

左光心、右光心和空间中的任意一点构成一个平面，右相机看到的这个点，必须落在“左相机那条射线”和基线所决定的平面上
写成向量共面：X_right · (T × (叉乘) R · X_left) = 0
叉乘写成反对称矩阵 [T]ₓ 后，就是 X_rightᵀ E X_left = 0，E = [T]ₓ R
E 是本质矩阵，这里的 X 是去掉内参以后的方向，不是原始像素

把像素关系 p = K (内参) · x 代回去：p_rightᵀ · F · p_left = 0，F = K_right⁻ᵀ · E · K_left⁻¹
F 是基础矩阵对左图一个像素，F p_left 是右图上的一条直线，对应点一定在这条线上，极线校正之后，这条线再变成同一行

CALIB_FIX_INTRINSIC 把已经算好的 K 和畸变锁住，这次只调整 R 和 T，E、F 由它们和内参直接算出来
calib_flags 继续保持 k2、k3、p1、p2 为 0，避免中部棋盘把高阶畸变和焦距混在一起
'''
rms_stereo, intrinsic_matrix_stereo_left, distortion_stereo_left, intrinsic_matrix_stereo_right, distortion_stereo_right, R, T, E, F = cv2.stereoCalibrate(
    obj_3D_points, left_2D_points, right_2D_points,
    intrinsic_matrix_left, distortion_left, intrinsic_matrix_right, distortion_right,
    img_size, criteria=stereo_criteria, # 控制优化何时停止
    flags=cv2.CALIB_FIX_INTRINSIC | calib_flags
    # 规定参与优化的变量：左右相机已经算好的内参和畸变固定内参，只优化 R 和 T
)

baseline = np.linalg.norm(T) # 基线长度

print("\n--- 标定结果 ---")
print(f"左相机单目 RMS: {rms_l:.4f} px")
print(f"右相机单目 RMS: {rms_r:.4f} px")
print(f"双目联合标定 RMS: {rms_stereo:.4f} px")
print(f"基线长度 ||T||: {baseline:.2f} mm")
print("左相机内参 K_left:\n", intrinsic_matrix_left)
print("右相机内参 K_right:\n", intrinsic_matrix_right)
print("旋转矩阵 R:\n", R)
print("平移向量 T:\n", T.ravel())


# 1.4 立体极线校正 (Stereo Rectification)
'''
stereoRectify 给左右相机各算一个旋转 R1、R2。新坐标是 X_left' = R1 X_left，X_right' = R2 X_right

这两个旋转分两步完成:
第一步把相对旋转 R 拆成两半，左右相机各转一半，使两条光轴变得平行，两个像平面也就平行。
第二步让两台相机再绕新光轴转同一个角度，使基线落到新坐标系的 x 轴上。
转完以后，两台虚拟相机之间不再有相对旋转，只剩一段水平平移：X_right' = X_left' - (B, 0, 0)

像平面平行，基线水平，所有极线都变成水平线。左图第 v 行的点，对应点就在右图第 v 行。
'''

# 校正后那对虚拟相机的参数（光轴平行，基线和极线/x轴平行，极点位于无穷远）
# R1、R2：R1 把左相机坐标系转到校正坐标系，R2 对右相机做同样的事，转完以后两条虚拟光轴平行，基线沿 x 轴
# P1、P2：投影矩阵，负责把校正坐标系里的三维点投到新图像上
# Q：视差图的深度映射矩阵，负责把像素视差转换为深度值
# roi1、roi2：校正后图像的有效区域，用于后续裁剪和计算深度图
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    intrinsic_matrix_left, distortion_left, intrinsic_matrix_right, distortion_right,
    img_size, R, T, alpha=0, flags=cv2.CALIB_ZERO_DISPARITY
)

# 保存标定与校正参数，供 Task 3 直接读取使用
np.savez(
    os.path.join(root_dir, "stereo_calibration_data_new.npz"),
    K_left=intrinsic_matrix_left, dist_left=distortion_left,
    K_right=intrinsic_matrix_right, dist_right=distortion_right,
    R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
    img_size=np.array(img_size)
)

# 计算去畸变和极线校正的映射表
# 校正图上的每个像素，应该到原图的哪个位置去取颜色。
'''
查找表里记下的是原照片上的位置，也就是还带着镜头弯曲的那张图
对校正图上的一个像素，计算顺序是：
用 P1 把它变回虚拟相机里的一条光线，再用 R1 的逆旋转转回真实左相机，最后用原来的 K 和畸变系数算出它落在原图的哪个像素，remap 直接到那张原图上取像素颜色。
去畸变和投到虚拟相机是同一次采样里完成的，中间没有另一张图。
'''
map1_x, map1_y = cv2.initUndistortRectifyMap(intrinsic_matrix_left, distortion_left, R1, P1, img_size, cv2.CV_32FC1)
map2_x, map2_y = cv2.initUndistortRectifyMap(intrinsic_matrix_right, distortion_right, R2, P2, img_size, cv2.CV_32FC1)


def save_epipolar_check(img_l_rect, img_r_rect, save_path, num_lines=18):
    # 将校正后的左右图横向拼接，并绘制等间距的绿色水平线，验证同行特征是否对齐
    canvas = np.hstack([img_l_rect.copy(), img_r_rect.copy()])
    h, w = canvas.shape[:2]
    for i in range(1, num_lines + 1):
        y = i * h // (num_lines + 1) # 计算每条水平线的 y 坐标
        cv2.line(canvas, (0, y), (w, y), (0, 255, 0), 2) # 绘制水平线
    canvas_small = cv2.resize(canvas, None, fx=0.35, fy=0.35)
    save_image(save_path, canvas_small)


# 生成标定板图像的极线校正对比图，用的是正面那张 2 / right02
cal_l_rect = cv2.remap(read_image(os.path.join(left_dir, "2.bmp")), map1_x, map1_y, cv2.INTER_LINEAR)
cal_r_rect = cv2.remap(read_image(os.path.join(right_dir, "right02.bmp")), map2_x, map2_y, cv2.INTER_LINEAR)
save_epipolar_check(cal_l_rect, cal_r_rect, os.path.join(output_dir, "2_epipolar_rectified_chessboard.png"))

# 校正后对应角点的 y 差就是极线残差；再用 R、T 把角点三角化，看方格边长是否回到 20 mm
edge_list = [] # 方格边长列表
dy_list = [] # 极线残差列表
for corners_l, corners_r in zip(left_2D_points, right_2D_points):

    # 任务一：量方格边长

    # 去畸变，把畸变像素坐标 → 理想无畸变坐标，默认输出归一化平面坐标
    # 这里不传 R 和 P，是因为这一步只要去掉畸变、回到真实相机里的方向，还不要投到虚拟相机的像素上
    # 后面量 |dy| 时才会把 R1、P1 传进去
    ul = cv2.undistortPoints(corners_l, intrinsic_matrix_left, distortion_left)
    ur = cv2.undistortPoints(corners_r, intrinsic_matrix_right, distortion_right)

    # 三角化
    Xh = cv2.triangulatePoints(
        np.hstack([np.eye(3), np.zeros((3, 1))]), # 左相机作为世界坐标系
        np.hstack([R, T.reshape(3, 1)]), # R,T 是右相机相对左相机的旋转、平移
        ul, ur,
    )

    X = (Xh[:3] / Xh[3]).T.reshape(pattern_size[1], pattern_size[0], 3) # [X/Z, Y/Z, 1]

    # 检验三角化出来棋盘格方格边长是否均匀：计算相邻像素之间的距离
    edge_list.append(np.linalg.norm(np.diff(X, axis=1), axis=2).ravel()) # 同一行、相邻列的 3D 点相减 → 棋盘格横向格子边长向量
    edge_list.append(np.linalg.norm(np.diff(X, axis=0), axis=2).ravel()) # 同一列、相邻行的 3D 点相减 → 棋盘格纵向格子边长向量

    # 任务二：量极线残差
    # 极线校正：校正图上的像素，应该到原图的哪个位置去取颜色
    # 同一个角点要先去畸变，再乘 R1 转到虚拟相机，最后用 P1 变成像素 (u, v)
    # undistortPoints 传入 R 和 P 时，这三步一次做完
    # pl、pr 才是虚拟相机图像上的位置，它们的纵坐标之差才是极线残差 |dy|
    pl = cv2.undistortPoints(corners_l, intrinsic_matrix_left, distortion_left, R=R1, P=P1).reshape(-1, 2)
    pr = cv2.undistortPoints(corners_r, intrinsic_matrix_right, distortion_right, R=R2, P=P2).reshape(-1, 2)
    dy_list.append(np.abs(pl[:, 1] - pr[:, 1]))

edges = np.concatenate(edge_list)
dys = np.concatenate(dy_list)
print(f"重建方格边长: 均值 {edges.mean():.3f} mm, 标准差 {edges.std():.3f} mm")
print(f"极线残差 |dy|: 均值 {dys.mean():.3f} px, 中位数 {np.median(dys):.3f} px")


# Task 2. 稠密深度图计算与 Patch Size 参数对比 (Dense Depth Map & Parameter Evaluation)
'''
根据双目三角测量公式：Z = (f * B) / d
其中 f = P1[0, 0] 为校正后的焦距，B = |P2[0, 3] / P2[0, 0]| 为基线长度，d 为像素视差

新图基线大约 141 mm，色轮和头骨都在 1.2~1.7 m，视差只有三百到四百像素
旧图物体近、基线更大，视差写死在 950~1350 px，换到这组图上搜索窗口会偏掉

为了抑制噪点，先将校正图缩放到 0.5 倍并进行双边滤波，
然后对比不同匹配窗口大小 block_size (Patch Size = 3, 7, 11, 15, 21) 对最终深度图质量的影响
'''
fx = P1[0, 0] # 校正后焦距
B = abs(P2[0, 3] / P2[0, 0]) # 基线长度
fB = abs(P2[0, 3]) # 基线长度乘以焦距
print(f"\n校正后焦距 fx = {fx:.2f} px, 基线 B = {B:.2f} mm")

# 色轮是 colors1 / color04，头骨模型是 head1 / head01
# 后面的视差中心是校正后在物体区域里统计的中位数，不是旧图的 1188 和 1280
# 色轮大约 320 px（深度约 1620 mm），头骨更近一些，大约 414 px（深度约 1260 mm）
scenes = [
    ("colorwheel", "colors1.bmp", "color04.bmp", 320),
    ("skull",      "head1.bmp",   "head01.bmp",  414),
]

# SGBM 的匹配窗口边长，也就是作业里的 patch size，必须是奇数
# 窗口小，边缘更细，弱纹理处更容易配错；窗口大，结果更平滑，但边缘会变厚
block_size_list = [3, 7, 11, 15, 21]

# 限制对比度的自适应直方图均衡
# 限制对比度，避免过曝或欠曝，tileGridSize 是每个块的大小，越大细节越少
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

for name, left_file, right_file, center_disp in scenes:
    img_l = read_image(os.path.join(left_dir, left_file))
    img_r = read_image(os.path.join(right_dir, right_file))

    # 极线校正：对双目图像做变换，让左右两幅图的极线变成水平、且同一条极线对齐
    rect_l = cv2.remap(img_l, map1_x, map1_y, cv2.INTER_LINEAR)
    rect_r = cv2.remap(img_r, map2_x, map2_y, cv2.INTER_LINEAR)

    # 保存校正后的左右图及水平极线图（用于报告 1.3 节展示去畸变与极线对齐结果）
    save_epipolar_check(rect_l, rect_r, os.path.join(output_dir, f"2_epipolar_rectified_{name}.png"))
    '''
    两张虚拟视图一直是分开的，没有被合成一张图。
    匹配只是用右图给左图的每个像素找对应点，三维点仍然落在左相机的校正坐标系里。
    '''

    # 0.5 倍下采样与双边滤波降噪
    scale = 0.5
    small_size = (int(img_size[0] * scale), int(img_size[1] * scale))
    sub_l = cv2.bilateralFilter(cv2.resize(rect_l, small_size, interpolation=cv2.INTER_AREA), 5, 30, 30)
    sub_r = cv2.bilateralFilter(cv2.resize(rect_r, small_size, interpolation=cv2.INTER_AREA), 5, 30, 30)

    # 增强灰度对比度，合并到通道中供 SGBM 匹配
    gray_l_eq = clahe.apply(cv2.cvtColor(sub_l, cv2.COLOR_BGR2GRAY))
    gray_r_eq = clahe.apply(cv2.cvtColor(sub_r, cv2.COLOR_BGR2GRAY))
    match_l = cv2.merge([sub_l[:, :, 0], sub_l[:, :, 1], gray_l_eq])
    match_r = cv2.merge([sub_r[:, :, 0], sub_r[:, :, 1], gray_r_eq])

    # 根据物体所在视差范围设置 minDisparity 和 numDisparities (需为 16 的整数倍)
    # 必须是 16 的倍数的是层数 numDisparities，这是 OpenCV 这一实现的规定
    min_disp_s = int(max(32, (int(center_disp * scale) - 128) // 16 * 16))
    num_disp_s = 256 # 最大视差，假设的视差层数

    # 左图左侧 0 ~ center_disp 超出右图视野，只保留右侧双目公共视野区
    x_crop = int(center_disp * 0.90)

    print(f"\n--- 场景 [{name}] 不同 block_size 深度图统计 ---")

    for bs in block_size_list:
        # SGBM (Semi-Global Block Matching，负责给左图的每个像素在右图同一行上找到对应点，从而得到视差)参数：
        # minDisparity：最小视差，左图每个像素往右看的最小视差，避免边缘视差过大
        # numDisparities：最大视差，左图每个像素往右看的最大视差，视差范围除以 16 得到整数个像素
        # blockSize：匹配窗口边长，必须是奇数
        # P1、P2：惩罚系数，越大越鼓励匹配，但噪点也会增多。P1 是小窗口，P2 是大窗口
        # uniquenessRatio：匹配点对之间的最小不一致性，太小容易配错，太大容易漏配
        # speckleWindowSize、speckleRange：平滑斑点大小和范围，越大越平滑，但也会漏掉小物体
        sgbm = cv2.StereoSGBM_create(
            minDisparity=min_disp_s,
            numDisparities=num_disp_s,
            blockSize=bs,
            P1=8 * 3 * (bs ** 2), # 小窗口惩罚系数
            P2=32 * 3 * (bs ** 2), # 大窗口惩罚系数
            uniquenessRatio=8, # 要求最优视差明显好于次优，否则当成匹配失败
            speckleWindowSize=120,
            speckleRange=2,
            disp12MaxDiff=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_HH # 用 Hirschmüller 的完整 8 方向动态规划
        )

        # SGBM 返回 16 位定点视差，除以 16.0 得到浮点像素视差，再乘以 2 还原回原图尺度
        # 例：SGBM 返回 disp_int=34 → 34 / 16 = 2.125 像素视差，再乘以 2 → 4.25 px

        # sgbm.compute 会给半分辨率图的每个像素留下一个视差
        # 匹配失败时这个数往往落在搜索范围的端点上，并不表示真的找到了对应点
        disp_s = sgbm.compute(match_l, match_r).astype(np.float32) / 16.0

        disp_s = cv2.medianBlur(disp_s, 5) # 中值滤波去噪
        disp = cv2.resize(disp_s, img_size, interpolation=cv2.INTER_NEAREST) / scale # 还原回原图尺度

        # 筛选有效视差并利用三角测量公式 Z = f * B / disp 计算深度值
        valid_mask = (disp > min_disp_s / scale + 4) & (disp < (min_disp_s + num_disp_s - 4) / scale)
        valid_mask[:, :x_crop] = False

        depth_map = np.zeros_like(disp, dtype=np.float32)
        depth_map[valid_mask] = fB / disp[valid_mask]
        # 旧图物体在 450~650 mm，门限写成了 400~900。这组图物体在 1200~1700 mm，白墙更远
        # 门限若仍是 400~900，色轮和头骨的有效像素会变成 0
        valid_mask &= (depth_map > 1000.0) & (depth_map < 2200.0)

        # 过滤面积过小的孤立背景噪点块
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(valid_mask.astype(np.uint8), connectivity=8)
        if num_labels > 1:
            keep = np.zeros(num_labels, dtype=bool)
            for k in range(1, num_labels):
                if stats[k, cv2.CC_STAT_AREA] >= 800:
                    keep[k] = True
            valid_mask = keep[labels]

        valid_ratio = valid_mask[:, x_crop:].mean()
        median_disp = np.median(disp[valid_mask]) if valid_mask.any() else 0.0
        median_z = np.median(depth_map[valid_mask]) if valid_mask.any() else 0.0
        print(f"block_size = {bs:2d} | 有效像素比例: {valid_ratio:.2%} | 视差中位数: {median_disp:.1f} px | 中位深度: {median_z:.1f} mm")

        # 将深度图归一化到 0~255 并使用 cv2.applyColorMap 转为彩色可视化深度图
        depth_norm = np.zeros_like(depth_map, dtype=np.uint8)
        if valid_mask.any():
            z_near = np.percentile(depth_map[valid_mask], 5)
            z_far = np.percentile(depth_map[valid_mask], 95)
            scaled = 1.0 - np.clip((depth_map[valid_mask] - z_near) / max(z_far - z_near, 1.0), 0.0, 1.0)
            depth_norm[valid_mask] = (scaled * 255.0).astype(np.uint8)

        depth_crop = depth_norm[:, x_crop:]
        depth_color = cv2.applyColorMap(depth_crop, cv2.COLORMAP_JET)
        depth_color[~valid_mask[:, x_crop:]] = 0

        save_image(os.path.join(output_dir, f"3_depth_{name}_bs{bs:02d}.png"), depth_color)

    # 保存对应的左图公共视野裁剪图，方便在报告中与深度图并排排版对比
    save_image(os.path.join(output_dir, f"3_left_overlap_{name}.png"), rect_l[:, x_crop:])

print("\n 实验运行完成")
