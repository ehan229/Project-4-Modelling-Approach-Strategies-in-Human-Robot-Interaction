import numpy as np
import pandas as pd
import math 

############################################################
# Global scale (棋盘格 -> 米)
############################################################

# NOTE: 临时假设：每个棋盘格约 0.1 m
# 等 Ronald 回复后，如果有更精确的 size（比如 0.08/0.12），只需要改这里
SCALE = 0.05   # [meter per grid]


############################################################
# Utility Functions (运动学和几何计算)
############################################################

def compute_speed(xs, ys, zs, fps):
    """
    Compute instantaneous speed (3D).
    输入坐标为棋盘格单位，内部转换为米。
    返回单位：m/s
    """
    dx = np.diff(xs) * SCALE
    dy = np.diff(ys) * SCALE
    dz = np.diff(zs) * SCALE
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    speed = dist * fps
    # 保持数组长度一致
    return np.append(speed, speed[-1]) if len(speed) > 0 else np.zeros_like(xs)


def compute_acceleration(speed, fps):
    """
    First derivative of speed.
    输入 speed 已经是 m/s，输出单位：m/s^2
    """
    dv = np.diff(speed)
    acc = dv * fps
    # 保持数组长度一致
    return np.append(acc, acc[-1]) if len(acc) > 0 else np.zeros_like(speed)


def compute_distance_to_robot(xs, zs, robot_position):
    """
    2D distance (XZ plane) to robot.
    输入 xs, zs 为棋盘格，内部转换为米。
    返回单位：m
    """
    rx, rz = robot_position
    dx = (xs - rx) * SCALE
    dz = (zs - rz) * SCALE
    return np.sqrt(dx**2 + dz**2)


def compute_path_length(xs, ys, zs):
    """
    Total path length.
    输入 xs,ys,zs 为棋盘格，内部转换为米。
    返回单位：m
    """
    dx = np.diff(xs) * SCALE
    dy = np.diff(ys) * SCALE
    dz = np.diff(zs) * SCALE
    return np.sum(np.sqrt(dx**2 + dy**2 + dz**2))


def compute_curvature(xs, zs):
    """
    Estimate trajectory curvature (2D XZ plane).
    输入 xs,zs 为棋盘格，内部转换为米。
    返回单位：1/m
    """
    if len(xs) < 3:
        return np.zeros_like(xs, dtype=float)
        
    # 转为米再做梯度
    xs_m = xs * SCALE
    zs_m = zs * SCALE
    
    dx = np.gradient(xs_m)
    dz = np.gradient(zs_m)
    ddx = np.gradient(dx)
    ddz = np.gradient(dz)
    
    num = np.abs(dx * ddz - dz * ddx)
    denom = (dx**2 + dz**2)**1.5 + 1e-6 
    curv = num / denom
    return np.nan_to_num(curv)


############################################################
# Movement start detection
############################################################

def find_movement_start(speed, movement_threshold=0.05):
    """
    Finds the index where speed first exceeds the threshold.
    movement_threshold: m/s
    """
    moving_indices = np.where(speed > movement_threshold)[0]
    
    if len(moving_indices) == 0:
        # 如果从未移动，则起点为最后一点
        return len(speed) - 1
    
    # 返回第一个移动的索引
    return moving_indices[0]


############################################################
# Approach / Arrival Segmentation
############################################################

# def split_approach_arrival(xs, ys, zs, fps, robot_position):
#     """
#     Intelligent arrival detection:
#     - direction convergence
#     - speed decay
#     - distance derivative approaching 0
#     """
#     speed = compute_speed(xs, ys, zs, fps)
#     dist  = compute_distance_to_robot(xs, zs, robot_position)

#     # compute direction angle at each step (in XZ plane)
#     dx = np.diff(xs) * SCALE
#     dz = np.diff(zs) * SCALE
#     angle = np.arctan2(dx, dz)

#     # movement start
#     start_idx = find_movement_start(speed)

#     # thresholds
#     WINDOW = 12
#     DIR_STD_MAX = 0.20       # radians (~11°)
#     SPEED_DECAY = 0.85       # speed falls to 85% of previous window
#     DIST_DERIV_MAX = 0.01    # m per frame

#     stop_idx = None

#     for i in range(start_idx + WINDOW*2, len(xs)):
#         w1 = slice(i - 2*WINDOW, i - WINDOW)
#         w2 = slice(i - WINDOW, i)

#         # direction convergence: angle variance decreasing
#         dir_std = np.std(angle[w2])

#         # speed decay: avg speed window2 < avg(window1) * decay factor
#         if np.mean(speed[w2]) < np.mean(speed[w1]) * SPEED_DECAY:

#             # distance derivative small
#             dist_deriv = np.abs(np.diff(dist[w2])).mean()

#             if dir_std < DIR_STD_MAX and dist_deriv < DIST_DERIV_MAX:
#                 stop_idx = i
#                 break

#     if stop_idx is None:
#         stop_idx = len(xs) - 1

#     return stop_idx


def split_approach_arrival(xs, ys, zs, fps, robot_position):
    """
    Final robust arrival detection = max(A, B, start_move + safety)
    Combines:
        - Scheme A: stable (speed + acc + dist std)
        - Scheme B: intelligent (direction + dist derivative + speed decay)
        - Safety rules: 
              arrival must occur AFTER start of movement
              arrival must be >= 0.5 seconds from movement start
    """

    # --------------------------------------------------------------
    # 0. Basic kinematics
    # --------------------------------------------------------------
    speed = compute_speed(xs, ys, zs, fps)
    accel = compute_acceleration(speed, fps)
    dist  = compute_distance_to_robot(xs, zs, robot_position)

    # Start movement
    start_idx = find_movement_start(speed)
    safety_frames = int(0.5 * fps)   # movement must last at least 0.5 sec
    min_valid_arrival = start_idx + safety_frames


    # --------------------------------------------------------------
    # 1. Scheme A: stable detection (speed + accel + dist std)
    # --------------------------------------------------------------
    WINDOW_A = 12
    SPEED_STOP = 0.20
    ACC_STOP   = 0.15
    DIST_STD_MAX = 0.05   # meters

    smooth_speed = pd.Series(speed).rolling(WINDOW_A, min_periods=1).mean()
    arrival_A = None

    for i in range(start_idx + WINDOW_A, len(xs)):
        ws = smooth_speed[i-WINDOW_A:i]
        wa = accel[i-WINDOW_A:i]
        wd = dist[i-WINDOW_A:i]

        if (ws.mean() < SPEED_STOP and
            np.abs(wa).mean() < ACC_STOP and
            np.std(wd) < DIST_STD_MAX):
            arrival_A = i
            break

    if arrival_A is None:
        arrival_A = len(xs) - 1


    # --------------------------------------------------------------
    # 2. Scheme B: intelligent (direction convergence + speed decay)
    # --------------------------------------------------------------
    dx = np.diff(xs)
    dz = np.diff(zs)
    angle = np.arctan2(dx, dz)

    WINDOW_B = 12
    DIR_STD_MAX = 0.20         # radians (~11 deg)
    SPEED_DECAY = 0.85
    DIST_DERIV_MAX = 0.01

    arrival_B = None

    for i in range(start_idx + WINDOW_B*2, len(xs)):
        w1 = slice(i - 2*WINDOW_B, i - WINDOW_B)
        w2 = slice(i - WINDOW_B, i)

        dir_std = np.std(angle[w2])
        speed_decay = (np.mean(speed[w2]) < np.mean(speed[w1]) * SPEED_DECAY)
        dist_deriv = np.abs(np.diff(dist[w2])).mean()

        if dir_std < DIR_STD_MAX and speed_decay and dist_deriv < DIST_DERIV_MAX:
            arrival_B = i
            break

    if arrival_B is None:
        arrival_B = len(xs) - 1


    # --------------------------------------------------------------
    # 3. Final safety logic
    # --------------------------------------------------------------

    # Must respect: movement must last >= 0.5 seconds
    final_arrival = max(arrival_A, arrival_B, min_valid_arrival)

    # Cannot exceed trajectory end
    final_arrival = min(final_arrival, len(xs) - 1)

    return final_arrival


############################################################
# Main Feature Extraction (核心社交特征提取)
############################################################

def extract_social_trajectory_features(df_3d, P1_3D, fps=50):
    """
    Extract comprehensive dynamic, geometric, and SOCIAL features 
    using R at origin (0,0,0) and P1_3D as a social reference.
    
    注意：
    - 输入 df_3d["X","Y","Z"] 为棋盘格单位
    - 所有距离相关特征会被转换为米
    - speed, accel 为 m/s, m/s^2
    """
    
    # 机器人 R 在原点（世界坐标）
    # TODO: 等 Ronald 确认后，如果机器人在别的位置，更新 R_X, R_Z 即可
    R_X, R_Y, R_Z = 0.0, 0.0, 0.0
    P1_X, P1_Y, P1_Z = P1_3D

    # --- 1. 获取轨迹数据 ---
    xs = df_3d["X"].values
    ys = df_3d["Y"].values
    zs = df_3d["Z"].values
    
    if len(xs) < 2:
        return {}
        
    # --- 2. 运动学计算 (基于整个轨迹计算速度/加速度，用于 Min/Max 特征) ---
    speed = compute_speed(xs, ys, zs, fps)       # m/s
    accel = compute_acceleration(speed, fps)     # m/s^2
    
    # --- 3. 索引和有效片段的确定 ---
    start_move_idx = find_movement_start(speed)
    arrival_idx = split_approach_arrival(xs, ys, zs, fps, robot_position=(R_X, R_Z))
    
    # 确保有效片段至少包含 2 个点用于计算长度和效率
    if start_move_idx >= arrival_idx:
        # 取 start_move_idx 和它之后的点 (如果存在)，用于计算角度
        effective_xs = xs[start_move_idx:]
        effective_ys = ys[start_move_idx:]
        effective_zs = zs[start_move_idx:]
        arrival_idx = min(start_move_idx + 1, len(xs) - 1)  # 保证有效片段长度 > 1
    else:
        # 有效片段：从启动到停止 (包含停止点)
        effective_xs = xs[start_move_idx: arrival_idx + 1]
        effective_ys = ys[start_move_idx: arrival_idx + 1]
        effective_zs = zs[start_move_idx: arrival_idx + 1]
        
    # 计算有效运动的时长 (关键修正)
    effective_frame_duration = len(effective_xs) - 1  # 运动段的帧数 = 点数 - 1
    if effective_frame_duration < 0:
        effective_frame_duration = 0
    
    # --- 4. 距离计算 (基于整个轨迹，单位：米) ---
    # R 在 (R_X, R_Z)，P1_3D 坐标也为棋盘格，要乘 SCALE
    dist_R = np.sqrt((xs - R_X)**2 + (zs - R_Z)**2) * SCALE
    dist_P1 = np.sqrt((xs - P1_X)**2 + (zs - P1_Z)**2) * SCALE
    
    # --- 5. 几何特征 (基于有效片段) ---
    # a) 路径效率 (Path Efficiency)
    straight_dist = np.sqrt(
        ((effective_xs[-1] - effective_xs[0]) * SCALE)**2 + 
        ((effective_ys[-1] - effective_ys[0]) * SCALE)**2 + 
        ((effective_zs[-1] - effective_zs[0]) * SCALE)**2
    )  # 单位：m
    
    total_length = compute_path_length(effective_xs, effective_ys, effective_zs)  # m
    path_efficiency = straight_dist / (total_length + 1e-6)
    
    # b) 社交接近角度 (Social Approach Angle)
    if start_move_idx >= len(xs) - 1:
        social_angle = np.nan
    else:
        # R->P1 向量（平面 XZ）
        R_P1_vec_x = (P1_X - R_X)
        R_P1_vec_z = (P1_Z - R_Z)
        # P2 初始运动向量
        P2_start_vec_x = xs[start_move_idx + 1] - xs[start_move_idx]
        P2_start_vec_z = zs[start_move_idx + 1] - zs[start_move_idx]
        
        # atan2 比例无关，是否乘 SCALE 不影响角度
        R_P1_angle = np.arctan2(R_P1_vec_x, R_P1_vec_z) 
        P2_approach_angle_abs = np.arctan2(P2_start_vec_x, P2_start_vec_z) 
        
        angle_diff = np.degrees(np.abs(P2_approach_angle_abs - R_P1_angle))
        social_angle = min(angle_diff, 360 - angle_diff)
    
    # c) 曲率 (基于有效片段，单位：1/m)
    curvature_vals = compute_curvature(effective_xs, effective_zs)

    # --- 6. Feature dictionary ---
    feats = {
        # 动态特征（全轨迹）
        "speed_mean":      float(np.mean(speed)),           # m/s
        "speed_max":       float(np.max(speed)),            # m/s
        "accel_mean_abs":  float(np.mean(np.abs(accel))),   # m/s^2
        "accel_max_abs":   float(np.max(np.abs(accel))),    # m/s^2

        # 距离特征（米）
        "dist_R_min":      float(np.min(dist_R)),           # m
        "dist_P1_min":     float(np.min(dist_P1)),          # m
        "dist_R_final":    float(dist_R[arrival_idx] if arrival_idx < len(dist_R) else dist_R[-1]),
        "dist_P1_final":   float(dist_P1[arrival_idx] if arrival_idx < len(dist_P1) else dist_P1[-1]),

        # 几何特征（米、无量纲、1/米）
        "path_length_total": float(total_length),           # m
        "path_efficiency":   float(path_efficiency),        # [0,1]
        "curvature_mean":    float(np.mean(curvature_vals)), 
        "curvature_max":     float(np.max(curvature_vals)), 

        # 社交特征
        "social_approach_angle_deg": float(social_angle) if not np.isnan(social_angle) else np.nan,
        
        # 时间特征（秒）
        "arrival_time_sec": float(effective_frame_duration / fps),  # 有效运动持续时间
        "total_time_sec":   float(len(xs) / fps)                    # 全轨迹记录时长
    }

    return feats
