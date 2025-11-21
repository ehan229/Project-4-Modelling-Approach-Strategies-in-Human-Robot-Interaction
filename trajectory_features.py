import numpy as np
import pandas as pd
import math 

############################################################
# Utility Functions (运动学和几何计算)
############################################################

def compute_speed(xs, ys, zs, fps):
    """Compute instantaneous speed (3D)."""
    dx = np.diff(xs)
    dy = np.diff(ys)
    dz = np.diff(zs)
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    speed = dist * fps
    # 保持数组长度一致
    return np.append(speed, speed[-1]) if len(speed) > 0 else np.zeros_like(xs)


def compute_acceleration(speed, fps):
    """First derivative of speed."""
    dv = np.diff(speed)
    acc = dv * fps
    # 保持数组长度一致
    return np.append(acc, acc[-1]) if len(acc) > 0 else np.zeros_like(speed)


def compute_distance_to_robot(xs, zs, robot_position):
    """2D distance (XZ plane) to robot."""
    rx, rz = robot_position
    return np.sqrt((xs - rx)**2 + (zs - rz)**2)


def compute_path_length(xs, ys, zs):
    """Total path length."""
    dx = np.diff(xs)
    dy = np.diff(ys)
    dz = np.diff(zs)
    # 返回总和
    return np.sum(np.sqrt(dx**2 + dy**2 + dz**2))


def compute_curvature(xs, zs):
    """Estimate trajectory curvature (2D XZ plane)."""
    if len(xs) < 3:
        return np.zeros_like(xs, dtype=float)
        
    dx = np.gradient(xs)
    dz = np.gradient(zs)
    ddx = np.gradient(dx)
    ddz = np.gradient(dz)
    
    num = np.abs(dx * ddz - dz * ddx)
    denom = (dx**2 + dz**2)**1.5 + 1e-6 
    curv = num / denom
    return np.nan_to_num(curv)

# --------------------------------------------------------------------------------------
# [新增辅助函数] 查找实际移动的起点 (用于修复 Bug 2)
# --------------------------------------------------------------------------------------
def find_movement_start(speed, movement_threshold=0.05):
    """Finds the index where speed first exceeds the threshold."""
    # 找到所有速度高于阈值的点
    moving_indices = np.where(speed > movement_threshold)[0]
    
    if len(moving_indices) == 0:
        # 如果从未移动，则起点为最后一点
        return len(speed) - 1
    
    # 返回第一个移动的索引
    return moving_indices[0]

# --------------------------------------------------------------------------------------
# Approach / Arrival Segmentation (分段函数) - 已修正 Bug 1
# --------------------------------------------------------------------------------------

def split_approach_arrival(xs, ys, zs, fps, robot_position):
    """
    Split trajectory into approach & arrival based on speed + distance stab.
    [修正]: 引入 MOVEMENT_THRESHOLD，确保停止点在实际移动后才被检测。
    """
    speed = compute_speed(xs, ys, zs, fps)
    dist = compute_distance_to_robot(xs, zs, robot_position)
    
    # --- [修正点 1]：定义运动和停止阈值 ---
    MOVEMENT_THRESHOLD = 0.05 # m/s 必须先超过这个速度才算开始移动
    STOP_SPEED = 0.1        # m/s
    STOP_FRAMES = 15
    DIST_STABLE = 0.02      # meters

    # 1. 找到 P2 开始移动的起点 (start_idx)
    start_idx = find_movement_start(speed, MOVEMENT_THRESHOLD)
    
    # 2. 从起点之后开始查找停止点
    stop_index = None

    # 从 start_idx 开始查找停止窗口
    for i in range(start_idx, len(speed) - STOP_FRAMES):
        window_s = speed[i:i + STOP_FRAMES]
        window_d = dist[i:i + STOP_FRAMES]

        if np.all(window_s < STOP_SPEED):
            if np.max(np.abs(np.diff(window_d))) < DIST_STABLE:
                stop_index = i
                break

    if stop_index is None:
        # 如果没有找到停止点，则将最后一个点作为停止点
        stop_index = len(xs) - 1

    return stop_index


############################################################
# Main Feature Extraction (核心社交特征提取)
############################################################
# [移除] extract_trajectory_features
# [移除] estimate_robot_position



# ... (其他 Utility Functions 保持不变) ...

def extract_social_trajectory_features(df_3d, P1_3D, fps=50):
    """
    Extract comprehensive dynamic, geometric, and SOCIAL features 
    using R at origin (0,0,0) and P1_3D as a social reference.
    
    [修正]: 修复 total_time/arrival_time 逻辑，确保它们表示有效运动持续时间。
    [修正]: 修复 path_length/efficiency/curvature，确保它们基于有效运动片段。
    """
    
    # 机器人 R 在原点
    R_X, R_Y, R_Z = 0.0, 0.0, 0.0
    P1_X, P1_Y, P1_Z = P1_3D

    # --- 1. 获取轨迹数据 ---
    xs = df_3d["X"].values
    ys = df_3d["Y"].values
    zs = df_3d["Z"].values
    
    if len(xs) < 2:
        return {}
        
    # --- 2. 运动学计算 (基于整个轨迹计算速度/加速度，用于 Min/Max 特征) ---
    speed = compute_speed(xs, ys, zs, fps)
    accel = compute_acceleration(speed, fps)
    
    # --- 3. 索引和有效片段的确定 ---
    start_move_idx = find_movement_start(speed)
    arrival_idx = split_approach_arrival(xs, ys, zs, fps, robot_position=(R_X, R_Z))
    
    # 确保有效片段至少包含 2 个点用于计算长度和效率
    # 如果 start_move_idx >= arrival_idx，则取一个点或两个点，但长度会接近 0
    if start_move_idx >= arrival_idx:
        # 取 start_move_idx 和它之后的点 (如果存在)，用于计算角度
        effective_xs = xs[start_move_idx:]
        effective_ys = ys[start_move_idx:]
        effective_zs = zs[start_move_idx:]
        arrival_idx = start_move_idx + 1 # 保证有效片段长度 > 1
    else:
        # 有效片段：从启动到停止 (包含停止点)
        effective_xs = xs[start_move_idx: arrival_idx + 1]
        effective_ys = ys[start_move_idx: arrival_idx + 1]
        effective_zs = zs[start_move_idx: arrival_idx + 1]
        
    # 计算有效运动的时长 (关键修正)
    effective_frame_duration = len(effective_xs) - 1 # 运动段的帧数 = 点数 - 1
    if effective_frame_duration < 0: effective_frame_duration = 0
    
    # --- 4. 距离计算 (基于整个轨迹) ---
    dist_R = np.sqrt(xs**2 + zs**2) 
    dist_P1 = np.sqrt((xs - P1_X)**2 + (zs - P1_Z)**2)
    
    # --- 5. 几何特征 (基于有效片段) ---
    
    # a) 路径效率 (Path Efficiency)
    straight_dist = np.sqrt((effective_xs[-1] - effective_xs[0])**2 + 
                            (effective_ys[-1] - effective_ys[0])**2 + 
                            (effective_zs[-1] - effective_zs[0])**2)
    
    # [修正] total_length 只计算有效运动片段的长度
    total_length = compute_path_length(effective_xs, effective_ys, effective_zs)
    path_efficiency = straight_dist / (total_length + 1e-6) 
    
    # b) 社交接近角度 (Social Approach Angle) 的计算逻辑不需要修改，因为它已经使用了 start_move_idx
    # ... (省略角度计算的中间代码)
    if start_move_idx >= len(xs) - 1:
        social_angle = np.nan
    else:
        R_P1_vec_x = P1_X - R_X
        R_P1_vec_z = P1_Z - R_Z
        P2_start_vec_x = xs[start_move_idx + 1] - xs[start_move_idx]
        P2_start_vec_z = zs[start_move_idx + 1] - zs[start_move_idx]
        R_P1_angle = np.arctan2(R_P1_vec_x, R_P1_vec_z) 
        P2_approach_angle_abs = np.arctan2(P2_start_vec_x, P2_start_vec_z) 
        angle_diff = np.degrees(np.abs(P2_approach_angle_abs - R_P1_angle))
        social_angle = min(angle_diff, 360 - angle_diff) 
    
    # c) 曲率 (基于有效片段)
    curvature_vals = compute_curvature(effective_xs, effective_zs)

    # --- 6. Feature dictionary ---
    feats = {
        # ... (动态特征仍基于整个轨迹计算) ...
        "speed_mean": float(np.mean(speed)),
        "speed_max": float(np.max(speed)),
        "accel_mean_abs": float(np.mean(np.abs(accel))), 
        "accel_max_abs": float(np.max(np.abs(accel))),

        # 距离特征 (Final 距离使用修正后的 arrival_idx，或原始的最后点)
        "dist_R_min": float(np.min(dist_R)),
        "dist_P1_min": float(np.min(dist_P1)), 
        # Final distance 应该在修正后的停止点 (arrival_idx) 上取值
        "dist_R_final": float(dist_R[arrival_idx] if arrival_idx < len(dist_R) else dist_R[-1]),
        "dist_P1_final": float(dist_P1[arrival_idx] if arrival_idx < len(dist_P1) else dist_P1[-1]),


        # 几何特征
        "path_length_total": float(total_length), # [修正] 有效运动长度
        "path_efficiency": float(path_efficiency), 
        "curvature_mean": float(np.mean(curvature_vals)), 
        "curvature_max": float(np.max(curvature_vals)), 

        # 社交特征
        "social_approach_angle_deg": float(social_angle) if not np.isnan(social_angle) else np.nan, 
        
        # [关键修正] 时间特征
        "arrival_time_sec": float(effective_frame_duration / fps), # P2 实际移动持续时间
        "total_time_sec": float(len(xs) / fps) # 保持原定义，代表总记录时长
    }

    return feats