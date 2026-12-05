import cv2
import numpy as np
import glob # 用于获取文件路径
import os

# Task 1. Finish intrinsic and extrinsic calibration

# 1.1 如何确定内角点数量？
# 内角点的定义是：位于棋盘格内部，黑白方格交汇的点，不包含最外围边缘上的点。
'''
横向有 8 个方格，内部交汇处有 7 个内角点。
纵向有 8 个方格，内部交汇处有 7 个内角点。
因此，pattern_size 就是 (7, 7)。
'''
pattern_size = (7, 7)
square_size = 17.0 # mm，每个方格的边长

# 1.2 构造世界坐标系中的 3D 点
# 棋盘格所在的平面定义为 Z=0 平面，原点在棋盘格左上角

# 原棋盘中有 pattern_size[0] * pattern_size[1] 个内角点，每个内角点在世界坐标系中的坐标为 (x, y, 0)
# 3 即指三个维度，其中 x 和 y 是内角点在棋盘格中的坐标，0 是 Z 坐标。
obj_world_3D = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)

# 给 obj_world_3D 的前两列 （即 x 和 y 列）赋值
# x 和 y 的取值范围是 0 到 pattern_size[0] - 1 和 0 到 pattern_size[1] - 1
'''
单位先用方格数来表示，后续引入每个方格的边长，即 square_size，来将方格数转换为实际长度。
(0, 0, 0), (1, 0, 0), (2, 0, 0), ... (6, 0, 0),
(0, 1, 0), (1, 1, 0), (2, 1, 0), ... (6, 1, 0),
...
(0, 6, 0), (1, 6, 0), (2, 6, 0), ... (6, 6, 0)
'''
obj_world_3D[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)

# 将方格数转换为实际长度
'''
(0, 0, 0), (17, 0, 0), (34, 0, 0), ... (102, 0, 0),
(0, 17, 0), (17, 17, 0), (34, 17, 0), ... (102, 17, 0),
...
(0, 102, 0), (17, 102, 0), (34, 102, 0), ... (102, 102, 0)
'''
obj_world_3D *= square_size

# 1.3 存储容器与图像读取
obj_3D_points = [] # 世界坐标系下的 3D 点
img_2D_points = [] # 图像坐标系下的 2D 点
success_paths = [] # 成功读取的图像路径

# 照片和标定结果都相对本文件定位，从 Lab 目录启动时也不会找错文件夹。
root_dir = os.path.dirname(os.path.abspath(__file__))
image_paths = sorted(glob.glob(os.path.join(root_dir, "photos", "*.bmp")))
print(image_paths) # 正常读取全部数据集
if len(image_paths) == 0:
    print("没有找到照片:", os.path.join(root_dir, "photos"))
    raise SystemExit(1)

for image_path in image_paths:
    img = cv2.imread(image_path)

    # 先转换为灰度图 (OpenCV 找角点必须在灰度图上进行)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, pattern_size)
    # ret：布尔值，True = 成功找到全部内角点；False = 检测失败
    # corners：如果检测成功，返回(N,1,2)格式的 numpy 数组
    # N 是内角点总数，每个元素[x,y]代表角点在图像上的像素坐标；失败时值为None

    if ret == True:
        # 亚像素细化提高精度
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
        # 迭代终止条件：(终止类型, 最大迭代次数, 精度阈值)
        # cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER：满足任一条件就停止迭代
        # TERM_CRITERIA_MAX_ITER：迭代达到最大次数就停止；TERM_CRITERIA_EPS：角点位置变化小于阈值就停止
        # 50：最大迭代次数；0.001：精度阈值

        corners_plus = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        # (11, 11): winSize，搜索窗口半宽w，完整窗口边长 2w+1 必须小于相邻两个内角点的像素距离。
        # (-1, -1): zeroZone，搜索窗口的中心偏离量，表示窗口中心不挖空。

        # obj_3D_points 里每次追加的都是同一份 obj_world_3D，描述被观测物体本身的三维点
        obj_3D_points.append(obj_world_3D)
        # img_2D_points 里存的是这张照片上的像素坐标 (u,v)，由于相机相对物体的位置不同，所以每张照片不同
        img_2D_points.append(corners_plus)
        '''
        obj_camera_3D = R * obj_world_3D + t

        R：旋转矩阵，描述相机相对于世界坐标系的旋转
        t：平移向量，描述相机相对于世界坐标系的平移
        obj_world_3D：世界坐标系下的 3D 点
        obj_camera_3D：相机坐标系下的 3D 点，标定后可以得到 R 和 t
        '''
        success_paths.append(image_path) # 成功读取的图像路径

        img = cv2.drawChessboardCorners(img, pattern_size, corners_plus, ret)
        img = cv2.resize(img, None, fx=0.4, fy=0.4)
        cv2.imshow('img', img)
        cv2.waitKey(0) # 显示图像，按任意键继续

# 1.4 标定相机
img_size = (gray.shape[1], gray.shape[0])
# 标定相机：输入世界坐标系下的 3D 点，图像坐标系下的 2D 点，图像尺寸，内参矩阵，畸变系数
rms, intrinsic_matrix, distortion, R, t = cv2.calibrateCamera(obj_3D_points, img_2D_points, img_size, None, None)
# cv2.calibrateCamera 是联合求解，同时优化出一套固定通用的内参，和每张图各自的外参。
# rms：重投影误差
# intrinsic_matrix：内参矩阵，描述相机内参，包括焦距、主点、畸变等，包含焦距 fx, fy 和主点 cx, cy
# distortion：畸变系数，描述相机畸变，包括径向畸变、切向畸变等
# R：旋转矩阵 R，描述相机相对于世界坐标系的旋转
# t：平移向量 t，描述相机相对于世界坐标系的平移
print(f"重投影误差 (RMS): {rms}")
print(f"内参矩阵 (intrinsic_matrix):\n{intrinsic_matrix}")
print(f"畸变系数 (distortion):\n{distortion}")
print(f"旋转矩阵 (R):\n{R}")
print(f"平移向量 (t):\n{t}")

# 1.5 计算重投影误差

# 重投影误差：计算每个 3D 点在图像上的投影点与检测到的角点之间的距离
# 距离越小，误差越小，说明标定结果越准确
records = []

# 记录每个图像的误差、旋转角度、距离、路径
for i in range(len(obj_3D_points)):
    # 计算每个 3D 点在图像上的投影点
    projected, _ = cv2.projectPoints(obj_3D_points[i], R[i], t[i], intrinsic_matrix, distortion)

    n = len(projected)
    err = cv2.norm(img_2D_points[i], projected, cv2.NORM_L2) / np.sqrt(n) # 计算每个 3D 点在图像上的投影点与检测到的角点之间的距离
    angle = np.linalg.norm(R[i]) * 180.0 / np.pi # 计算每个图像的旋转角度
    distance = np.linalg.norm(t[i]) # 相机光心到标定靶的直线距离

    # 记录每个图像的误差、旋转角度、距离、路径
    # 对已有的数据集进行筛选，保留误差最小的图像
    records.append((err, angle, distance, success_paths[i]))

records.sort(key=lambda item: item[0], reverse=True)
# 对记录进行排序，按照误差从小到大排序
print(f"成功 {len(records)} / 文件夹 {len(image_paths)}")
for err, angle, distance, path in records:
    print(f"{err:.3f} px   {angle:5.1f} deg   {distance:6.1f} mm   {path}")

np.savez(os.path.join(root_dir, "calibration_data.npz"), intrinsic_matrix=intrinsic_matrix, distortion=distortion, R=np.array(R), t=np.array(t), success_paths=np.array([os.path.relpath(path, root_dir) for path in success_paths]))
print("标定数据已保存至 calibration_data.npz") # 保存标定数据，方便后续使用
