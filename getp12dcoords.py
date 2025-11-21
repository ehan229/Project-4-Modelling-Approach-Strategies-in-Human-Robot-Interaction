import os
import cv2
from ultralytics import YOLO
import numpy as np
from utils import undistort_points

camera_matrices_path = "stereo_camera_matrices.npz"

# 检查文件是否存在，防止因文件路径错误导致崩溃
if not os.path.exists(camera_matrices_path):
    raise FileNotFoundError(f"找不到摄像机矩阵文件: {camera_matrices_path}. 请检查路径是否正确。")
    
npzfile = np.load(camera_matrices_path)

# 从 NPZ 文件中加载所有摄像机矩阵和畸变系数
# 注意：确保这里加载的顺序与生成 NPZ 文件时的顺序一致
K_SIDE = npzfile['arr_0']
DIST_SIDE = npzfile['arr_1'] # 注意：原始代码中这里是 DIST_SIDE
K_FRONT = npzfile['arr_2']
DIST_FRONT = npzfile['arr_3']
R_m = npzfile['arr_4']
T_m = npzfile['arr_5']
# --- 摄像机矩阵加载完毕 ---

# 确保这个函数定义在你调用它之前
def get_fixed_3d_location(xc_f, yc_f, xc_s, yc_s, 
                          K_FRONT, DIST_FRONT, K_SIDE, DIST_SIDE, R_m, T_m):
    '''
    对一个静止点进行三角测量，以确定其在世界坐标系中的 3D 位置。
    需要输入该点在两个摄像头中的 2D 原始像素坐标。
    
    注意：undistort_points 函数必须在当前脚本或导入的模块中可用。
    '''
    
    # 1. 准备 2D 点 (需要 reshape 成 (N, 2) 形式)
    pts_front_2d = np.array([[xc_f, yc_f]])
    pts_side_2d = np.array([[xc_s, yc_s]])
    
    # 2. 去畸变 (假设 undistort_points 可用)
    pts_front_undist = undistort_points(pts_front_2d, K_FRONT, DIST_FRONT)
    pts_side_undist = undistort_points(pts_side_2d, K_SIDE, DIST_SIDE)
    
    # 3. 定义投影矩阵 (使用正面摄像头作为世界原点)
    P_front = K_FRONT @ np.hstack((np.eye(3), np.zeros((3,1))))
    P_side = K_SIDE @ np.hstack((R_m, T_m))
    
    # 4. 三角测量 (cv2.triangulatePoints 需要 (2, N) 形式的输入)
    pts4D = cv2.triangulatePoints(P_front, P_side, pts_front_undist.T, pts_side_undist.T)
    
    # 5. 转换为 3D 世界坐标 (非齐次坐标)
    # 3D = 4D[:3] / 4D[3]
    pts3D = (pts4D[:3] / pts4D[3]).T
    
    # 返回 (X, Y, Z) 坐标
    return pts3D[0]

# 注意：如果 DIST_SIDE 在你的脚本中命名为 DIST_SIDE，请将上面函数中的 DIST_DIST 更改为 DIST_SIDE。

def compute_center(x1, y1, x2, y2):
    """Return center (x, y) of a bounding box."""
    xc = (x1 + x2) / 2
    yc = (y1 + y2) / 2
    return xc, yc

def get_p1_2d_coords(video_path, yolo_model_path, scale=0.5, frame_to_check=10):
    '''
    使用 YOLO 模型在视频的特定帧中定位最左边的人 (P1)，
    并返回其原始 (非缩放) 像素中心坐标。
    '''
    
    # 假设 frame_size = (1920, 1080)
    
    yolo_model = YOLO(yolo_model_path)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None, None
    
    # 跳到指定的帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_to_check)
    ret, frame_raw = cap.read()
    cap.release()
    
    if not ret:
        print(f"Error: Could not read frame {frame_to_check} from {video_path}")
        return None, None

    # 缩放图像进行 YOLO 推理
    frame_scaled = cv2.resize(frame_raw, None, fx=scale, fy=scale)
    
    # People detection
    # 使用 track 模式可能需要多帧，这里用 predict 模式更简单
    results = yolo_model.predict(frame_scaled, verbose=False) 
    
    
    # 1. 过滤出所有“人”的检测框 (cls=0)
    people_boxes = []
    if results:
        for result in results[0].boxes:
            if int(result.cls[0]) == 0:
                people_boxes.append(result.xyxy[0].tolist())
    
    if not people_boxes:
        print(f"Warning: No people detected in frame {frame_to_check} of {video_path}")
        return None, None
        
    # 2. 找到最左边的框 (P1)
    # 按 x1 坐标 (左上角 x) 排序，最小的 x1 对应最左边的人
    people_boxes.sort(key=lambda box: box[0]) 
    
    x1_scaled, y1_scaled, x2_scaled, y2_scaled = people_boxes[0]
    
    # 3. 计算中心点 (缩放坐标)
    xc_scaled, yc_scaled = compute_center(x1_scaled, y1_scaled, x2_scaled, y2_scaled)
    
    # 4. 转换回原始像素坐标 (用于三角测量)
    xc_orig = xc_scaled / scale
    yc_orig = yc_scaled / scale
    
    print(f"P1 successfully located in {video_path} (Frame {frame_to_check})")
    return int(xc_orig), int(yc_orig)


# --- 在您的主运行脚本中调用 ---
# 假设您已定义了 videos_folder, yolo_model_path, scale=0.5
videos_folder = "data/videos"
yolo_model_path = "models/yolov8n.pt"
scale = 0.5
# 找到一个实验参与者 ID，例如 'p10_01'
participant_id = 'p10_01' 

# 假设视频文件名为 p10_01_f.mp4 和 p10_01_s.mp4
video_f = os.path.join(videos_folder, f"{participant_id}_f.mp4") 
video_s = os.path.join(videos_folder, f"{participant_id}_s.mp4")

# 获取 P1 在 Front Camera 的 2D 坐标
xc_P1_f, yc_P1_f = get_p1_2d_coords(video_f, yolo_model_path, scale=0.5)

# 获取 P1 在 Side Camera 的 2D 坐标
xc_P1_s, yc_P1_s = get_p1_2d_coords(video_s, yolo_model_path, scale=0.5)

# --- 验证 P1 坐标并计算 3D 位置 ---
if xc_P1_f and xc_P1_s:
    print("\n--- P1 2D Coordinates ---")
    print(f"Front: ({xc_P1_f}, {yc_P1_f})")
    print(f"Side: ({xc_P1_s}, {yc_P1_s})")
    
    P1_3D = get_fixed_3d_location(xc_P1_f, yc_P1_f, xc_P1_s, yc_P1_s, 
                                  K_FRONT, DIST_FRONT, K_SIDE, DIST_SIDE, R_m, T_m)
    
    print(f"\n--- P1 3D Position P1: {P1_3D} ---")