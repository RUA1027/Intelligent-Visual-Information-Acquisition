import os
import cv2
import numpy as np

root_dir = os.path.dirname(os.path.abspath(__file__))
lab5_dir = os.path.dirname(root_dir)
photo_dir = os.path.join(lab5_dir, "lab5 photos")
left_dir = os.path.join(photo_dir, "lab5_left")
right_dir = os.path.join(photo_dir, "lab5_right")
output_dir = os.path.join(root_dir, "depth_results")
os.makedirs(output_dir, exist_ok=True)

def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def save_image(path, img):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img)[1].tofile(path)

calib = np.load(os.path.join(root_dir, "stereo_calibration_data_new.npz"))
intrinsic_left = calib["K_left"]
distortion_left = calib["dist_left"]
intrinsic_right = calib["K_right"]
distortion_right = calib["dist_right"]
R1 = calib["R1"]
R2 = calib["R2"]

# 一个三维点 (X, Y, Z) 落到左右新图上的位置，由 P1、P2 决定
P1 = calib["P1"] # 校正后左相机向虚拟相机的投影矩阵
P2 = calib["P2"] # 校正后右相机向虚拟相机的投影矩阵
Q = calib["Q"] # Q 负责把左相机图中的 (u, v) 和该点视差 d 一起变回三维点

img_size = (int(calib["img_size"][0]), int(calib["img_size"][1]))
print("图像尺寸 (宽, 高):", img_size)

fx = P1[0, 0]
B = abs(P2[0, 3] / P2[0, 0])
fB = abs(P2[0, 3])

# map_left_x 和 map_left_y 的每个位置记录的是：校正图上的这个像素，应该到原图的哪一个 (x, y) 去取样
map_left_x, map_left_y = cv2.initUndistortRectifyMap(intrinsic_left, distortion_left, R1, P1, img_size, cv2.CV_32FC1)
map_right_x, map_right_y = cv2.initUndistortRectifyMap(intrinsic_right, distortion_right, R2, P2, img_size, cv2.CV_32FC1)

img24_left = read_image(os.path.join(left_dir, "24.bmp"))
img24_right = read_image(os.path.join(right_dir, "24.bmp"))
rect24_left = cv2.remap(img24_left, map_left_x, map_left_y, cv2.INTER_LINEAR)
rect24_right = cv2.remap(img24_right, map_right_x, map_right_y, cv2.INTER_LINEAR)
gray24_left = cv2.cvtColor(rect24_left, cv2.COLOR_BGR2GRAY)
gray24_right = cv2.cvtColor(rect24_right, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create(nfeatures = 10000)
keypoints24_left, discriptors24_left = sift.detectAndCompute(gray24_left, None)
keypoints24_right, discriptors24_right = sift.detectAndCompute(gray24_right, None)
distances_pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(discriptors24_left, discriptors24_right, k = 2)

points_left = []
points_right = []
for first, second in distances_pairs:
    if first.distance < 0.75 * second.distance:
        p_left = keypoints24_left[first.queryIdx].pt
        p_right = keypoints24_right[first.trainIdx].pt
        dy = p_left[1] - p_right[1] # 同一列的行差
        disp = p_left[0] - p_right[0] # 同一行的列差
        if abs(dy) < 40 and disp > 0 and disp < 900:
            points_left.append(p_left)
            points_right.append(p_right)

points_left = np.array(points_left, dtype = np.float64)
points_right = np.array(points_right, dtype = np.float64)

print("可用匹配点:", len(points_left))
if len(points_left) < 30:
    print("点太少，检查图片是否匹配")
    raise SystemExit(1)
disp_list = points_left[:, 0] - points_right[:, 0]
dy_list = np.abs(points_left[:, 1] - points_right[:, 1])
print("对齐前行差中位数:", round(float(np.median(dy_list)), 2), "px")
print("视差中位数:", round(float(np.median(disp_list)), 1), "px")

x_left = points_left[:, 0]
y_left = points_left[:, 1]
x_right = points_right[:, 0]
y_right = points_right[:, 1]

# 每一行是一个匹配点：[-x_left, x_right, y_right, 1]
A = np.zeros((len(points_left), 4), dtype=np.float64)
A[:, 0] = -x_left
A[:, 1] = x_right
A[:, 2] = y_right
A[:, 3] = 1

coef, _, _, _ = np.linalg.lstsq(A, y_left, rcond=None)
predicted = A @ coef
residual = np.abs(predicted - y_left)

# 第一次拟合里混着配错的点。残差小于 3 px 的留下，再求一次
good = residual < 3
coef, _, _, _ = np.linalg.lstsq(A[good], y_left[good], rcond=None)
s = coef[0]
a = coef[1]
b = coef[2]
c = coef[3]

dy_before = np.median(np.abs(y_left[good] - y_right[good]))
y_left_new = y_left[good] + s * (x_left[good] - img_size[0] / 2)
y_right_new = a * x_right[good] + b * y_right[good] + (c - s * img_size[0] / 2)
dy_after = np.median(np.abs(y_left_new - y_right_new))
print("对齐后行差中位数:", round(float(dy_after), 2), "px")
print("参与拟合的点数:", int(good.sum()))
print("对齐前这些点的行差:", round(float(dy_before), 2), "px")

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

aligned24_left = cv2.warpAffine(rect24_left, M_left, img_size)
aligned24_right = cv2.warpAffine(rect24_right, M_right, img_size)

# 左右拼在一起，绿线应穿过同一排散斑
canvas = np.hstack((aligned24_left, aligned24_right))
h, w = canvas.shape[:2]
for i in range(1, 16):
    y = i * h // 16
    cv2.line(canvas, (0, y), (w, y), (0, 255, 0), 2)
small = cv2.resize(canvas, None, fx=0.35, fy=0.35)
save_image(os.path.join(output_dir, "1_epipolar.png"), small)

gray_left = {}
gray_right = {}
color_left = {}
for idx in range(1, 25):
    img_left = read_image(os.path.join(left_dir, str(idx) + ".bmp"))
    img_right = read_image(os.path.join(right_dir, str(idx) + ".bmp"))
    rect_left = cv2.remap(img_left, map_left_x, map_left_y, cv2.INTER_LINEAR)
    rect_right = cv2.remap(img_right, map_right_x, map_right_y, cv2.INTER_LINEAR)
    aligned_left = cv2.warpAffine(rect_left, M_left, img_size)
    aligned_right = cv2.warpAffine(rect_right, M_right, img_size)
    gray_left[idx] = cv2.cvtColor(aligned_left, cv2.COLOR_BGR2GRAY)
    gray_right[idx] = cv2.cvtColor(aligned_right, cv2.COLOR_BGR2GRAY)
    color_left[idx] = aligned_left

print("24 对已经校正")

# Task 2. 24 号散斑，窗口匹配
block_size = 7
small_w = img_size[0] // 2
small_h = img_size[1] // 2
small_left = cv2.resize(gray_left[24], (small_w, small_h), interpolation=cv2.INTER_AREA)
small_right = cv2.resize(gray_right[24], (small_w, small_h), interpolation=cv2.INTER_AREA)

# 半分辨率上的视差大约是 144 px。往近处、远处各留一段
# 16 的整数倍是 SGBM 的要求
min_disp_small = int((144 - 80) / 16) * 16
num_disp_small = 16 * 12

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

# compute 返回的视差放大了 16 倍，除回去才是像素
disp_small = sgbm.compute(small_left, small_right).astype(np.float32) / 16.0
disp_small = cv2.medianBlur(disp_small, 5)
disp_speckle = cv2.resize(disp_small, img_size, interpolation=cv2.INTER_NEAREST)
disp_speckle = disp_speckle * 2

disp_min = min_disp_small * 2
disp_max = (min_disp_small + num_disp_small) * 2
valid_speckle = disp_speckle > disp_min + 4
valid_speckle = valid_speckle & (disp_speckle < disp_max - 4)

depth_speckle = np.zeros(disp_speckle.shape, dtype=np.float32)
depth_speckle[valid_speckle] = fB / disp_speckle[valid_speckle]
# 头骨和屏幕都在 1 米多，桌面和很远的背景去掉
valid_speckle = valid_speckle & (depth_speckle > 1000) & (depth_speckle < 2500)

print("散斑有效像素:", int(valid_speckle.sum()))
if valid_speckle.any():
    print("散斑中位深度:", round(float(np.median(depth_speckle[valid_speckle])), 1), "mm")

vis = np.zeros(depth_speckle.shape, dtype=np.uint8)
if valid_speckle.any():
    z_near = np.percentile(depth_speckle[valid_speckle], 5)
    z_far = np.percentile(depth_speckle[valid_speckle], 95)
    for row in range(vis.shape[0]):
        for col in range(vis.shape[1]):
            if not valid_speckle[row, col]:
                continue
            z = depth_speckle[row, col]
            value = 1.0 - (z - z_near) / (z_far - z_near)
            if value < 0:
                value = 0
            if value > 1:
                value = 1
            vis[row, col] = int(value * 255)

depth_color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
depth_color[valid_speckle == False] = 0
save_image(os.path.join(output_dir, "2_depth_speckle.png"), depth_color)

vis = np.zeros(depth_speckle.shape, dtype=np.uint8)
if valid_speckle.any():
    z_near = np.percentile(depth_speckle[valid_speckle], 5)
    z_far = np.percentile(depth_speckle[valid_speckle], 95)
    z = depth_speckle[valid_speckle]
    value = 1.0 - (z - z_near) / (z_far - z_near)
    value[value < 0] = 0
    value[value > 1] = 1
    vis[valid_speckle] = (value * 255).astype(np.uint8)

depth_color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
depth_color[valid_speckle == False] = 0
save_image(os.path.join(output_dir, "2_depth_speckle.png"), depth_color)

# Task 3. 格雷码 + 四步相移
n_bits = 8
period_px = 1920.0 / 256.0
gray_pairs = [(3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18)]
phase_ids = [19, 20, 21, 22]

def decode_projector_column(gray_img):
    white = gray_img[1].astype(np.float32)
    black = gray_img[2].astype(np.float32)
    valid = (white - black) > 20

    bits = np.zeros(white.shape, dtype=np.int32)
    for pos_id, inv_id in gray_pairs:
        pos = gray_img[pos_id].astype(np.float32)
        inv = gray_img[inv_id].astype(np.float32)
        # 正反图几乎一样时，这一位不能硬判 0 或 1
        valid = valid & (np.abs(pos - inv) > 4)
        one = (pos > inv).astype(np.int32)
        bits = bits * 2 + one

    number = bits.copy()
    shift = 1
    while shift < n_bits:
        number = number ^ (number >> shift)
        shift = shift * 2

    i0 = gray_img[phase_ids[0]].astype(np.float32)
    i90 = gray_img[phase_ids[1]].astype(np.float32)
    i180 = gray_img[phase_ids[2]].astype(np.float32)
    i270 = gray_img[phase_ids[3]].astype(np.float32)
    phase = np.arctan2(i90 - i270, i0 - i180)
    phase = np.mod(phase, 2 * np.pi)
    # 四张正弦图几乎没变化时，相位没有意义
    amp = 0.5 * np.sqrt((i0 - i180) ** 2 + (i90 - i270) ** 2)
    valid = valid & (amp > 3)

    column = (number.astype(np.float32) + phase / (2 * np.pi)) * period_px
    return column, valid

column_left, valid_code_left = decode_projector_column(gray_left)
column_right, valid_code_right = decode_projector_column(gray_right)
print("左图能解码的像素比例:", round(float(valid_code_left.mean()) * 100, 2), "%")

h, w = column_left.shape
disp_gray = np.zeros((h, w), dtype=np.float32)
valid_gray = np.zeros((h, w), dtype=bool)

for y in range(h):
    x_right = np.flatnonzero(valid_code_right[y])
    x_left = np.flatnonzero(valid_code_left[y])
    if len(x_right) < 30 or len(x_left) < 30:
        continue

    code_right = column_right[y, x_right]
    order = np.argsort(code_right)
    code_right = code_right[order]
    x_right_sorted = x_right[order]

    code_left = column_left[y, x_left]
    pos = np.searchsorted(code_right, code_left)
    pos[pos < 1] = 1
    pos[pos > len(code_right) - 1] = len(code_right) - 1

    dist_to_smaller = np.abs(code_right[pos - 1] - code_left)
    dist_to_larger = np.abs(code_right[pos] - code_left)
    choose_smaller = dist_to_smaller <= dist_to_larger
    nearest = pos.copy()
    nearest[choose_smaller] = pos[choose_smaller] - 1

    code_diff = np.abs(code_right[nearest] - code_left)
    disp = x_left.astype(np.float32) - x_right_sorted[nearest].astype(np.float32)
    good = (code_diff < 2) & (disp > 150) & (disp < 550)
    disp_gray[y, x_left[good]] = disp[good]
    valid_gray[y, x_left[good]] = True

depth_gray = np.zeros((h, w), dtype=np.float32)
depth_gray[valid_gray] = fB / disp_gray[valid_gray]
valid_gray = valid_gray & (depth_gray > 1000) & (depth_gray < 2500)

print("格雷码有效像素:", int(valid_gray.sum()))
if valid_gray.any():
    print("格雷码中位深度:", round(float(np.median(depth_gray[valid_gray])), 1), "mm")

vis = np.zeros(depth_gray.shape, dtype=np.uint8)
if valid_gray.any():
    z_near = np.percentile(depth_gray[valid_gray], 5)
    z_far = np.percentile(depth_gray[valid_gray], 95)
    z = depth_gray[valid_gray]
    value = 1.0 - (z - z_near) / (z_far - z_near)
    value[value < 0] = 0
    value[value > 1] = 1
    vis[valid_gray] = (value * 255).astype(np.uint8)

depth_color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
depth_color[valid_gray == False] = 0
save_image(os.path.join(output_dir, "2_depth_gray.png"), depth_color)

filled = disp_gray.copy()
filled[valid_gray == False] = np.median(disp_gray[valid_gray])

d_min = float(disp_gray[valid_gray].min())
d_max = float(disp_gray[valid_gray].max())
scale = d_max - d_min
if scale < 1:
    scale = 1

tmp = (filled - d_min) / scale * 255
tmp[tmp < 0] = 0
tmp[tmp > 255] = 255
tmp = tmp.astype(np.uint8)
tmp = cv2.medianBlur(tmp, 31)
disp_gray = tmp.astype(np.float32) / 255.0 * scale + d_min

screen_z = float(np.median(depth_gray[valid_gray]))
closer = valid_gray & (depth_gray < screen_z - 40)
print("格雷码中位深度:", round(screen_z, 1), "mm")
print("比屏幕近 40 mm 以上的像素:", int(closer.sum()))
if closer.any():
    print("这些像素的中位深度:", round(float(np.median(depth_gray[closer])), 1), "mm")

def write_ply(path, disp, mask, color_bgr):
    points_3d = cv2.reprojectImageTo3D(disp, Q)
    pts = points_3d[mask]
    bgr = color_bgr[mask]

    step = max(1, len(pts) // 80000)
    pts = pts[::step]
    bgr = bgr[::step]

    r = bgr[:, 2]
    g = bgr[:, 1]
    b = bgr[:, 0]
    rgb = np.stack((r, g, b), axis=1)

    f = open(path, "w")
    f.write("ply\n")
    f.write("format ascii 1.0\n")
    f.write("element vertex %d\n" % len(pts))
    f.write("property float x\n")
    f.write("property float y\n")
    f.write("property float z\n")
    f.write("property uchar red\n")
    f.write("property uchar green\n")
    f.write("property uchar blue\n")
    f.write("end_header\n")
    for i in range(len(pts)):
        x, y, z = pts[i]
        f.write("%.3f %.3f %.3f %d %d %d\n" % (x, y, z, rgb[i, 0], rgb[i, 1], rgb[i, 2]))
    f.close()
    print(path, "点数:", len(pts))

write_ply(os.path.join(output_dir, "speckle.ply"), disp_speckle, valid_speckle, color_left[1])
write_ply(os.path.join(output_dir, "skull_gray.ply"), disp_gray, closer, color_left[1])
