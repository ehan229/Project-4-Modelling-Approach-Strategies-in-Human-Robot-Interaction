import numpy as np
import pandas as pd
import math

SCALE = 1  


############################################################
# --------- Utility Functions (kinematics + geometry) -----
############################################################

def compute_speed(xs, ys, zs, fps):
    dx = np.diff(xs) * SCALE
    dy = np.diff(ys) * SCALE
    dz = np.diff(zs) * SCALE
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    speed = dist * fps
    return np.append(speed, speed[-1]) if len(speed) else np.zeros_like(xs)


def compute_acceleration(speed, fps):
    dv = np.diff(speed)
    acc = dv * fps
    return np.append(acc, acc[-1]) if len(acc) else np.zeros_like(speed)


def compute_path_length(xs, ys, zs):
    dx = np.diff(xs) * SCALE
    dy = np.diff(ys) * SCALE
    dz = np.diff(zs) * SCALE
    return np.sum(np.sqrt(dx**2 + dy**2 + dz**2))


def compute_curvature(xs, zs):
    if len(xs) < 3:
        return np.zeros_like(xs)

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
# --------- Movement start detection -----------------------
############################################################

def find_movement_start(speed, movement_threshold=0.05):
    moving = np.where(speed > movement_threshold)[0]
    return moving[0] if len(moving) else len(speed)-1


############################################################
# --------- Arrival detection -----------------------------
############################################################

def split_approach_arrival(xs, ys, zs, fps, robot_position):
    """
    Detect arrival when:
    - distance to robot reaches local minimum
    - speed becomes very small
    """
    R_X, R_Z = robot_position

    dx = (xs - R_X) * SCALE
    dz = (zs - R_Z) * SCALE
    dist = np.sqrt(dx**2 + dz**2)

    speed = compute_speed(xs, ys, zs, fps)

    STOP_SPEED = 0.001
    W = 5

    for i in range(W, len(xs)-W):

        # distance local minimum?
        if not (dist[i] < dist[i-1] and dist[i] < dist[i+1]):
            continue

        # nearly stopped?
        if speed[i] < STOP_SPEED:
            return i

    return len(xs)-1


############################################################
# --------- Main SOCIAL FEATURE EXTRACTION ----------------
############################################################

def extract_social_trajectory_features(df_3d, df_p1, fps=50, robot_position=(-0.322, 1.978)):
    """
    df_3d: newcomer trajectory  (X,Y,Z in grid)
    df_p1: P1 trajectory        (X,Y,Z in grid)
    robot_position: (X_r, Z_r)
    """

    R_X, R_Z = robot_position

    xs = df_3d["X"].values
    ys = df_3d["Y"].values
    zs = df_3d["Z"].values

    P1_X = df_p1["X"].values
    P1_Y = df_p1["Y"].values
    P1_Z = df_p1["Z"].values

    if len(xs) < 2:
        return {}

    # ---------- 1. SPEEED + ACCEL ----------
    speed = compute_speed(xs, ys, zs, fps)
    accel = compute_acceleration(speed, fps)

    # ---------- 2. MOVEMENT START ----------
    start_move_idx = find_movement_start(speed)

    # ---------- 3. ARRIVAL ----------
    arrival_idx = split_approach_arrival(xs, ys, zs, fps, robot_position)

    # ensure correct segment
    if start_move_idx >= arrival_idx:
        arrival_idx = min(start_move_idx + 1, len(xs)-1)

    eff_xs = xs[start_move_idx: arrival_idx+1]
    eff_ys = ys[start_move_idx: arrival_idx+1]
    eff_zs = zs[start_move_idx: arrival_idx+1]

    eff_frames = len(eff_xs) - 1
    if eff_frames < 0: eff_frames = 0

    # ---------- 4. DISTANCES ----------
    dist_R = np.sqrt((xs - R_X)**2 + (zs - R_Z)**2) * SCALE
    dist_P1 = np.sqrt((xs - P1_X)**2 + (zs - P1_Z)**2) * SCALE

    # ---------- 5. PATH FEATURES ----------
    straight_dist = np.sqrt(
        ((eff_xs[-1] - eff_xs[0]) * SCALE) ** 2 +
        ((eff_ys[-1] - eff_ys[0]) * SCALE) ** 2 +
        ((eff_zs[-1] - eff_zs[0]) * SCALE) ** 2
    )
    total_length = compute_path_length(eff_xs, eff_ys, eff_zs)
    path_efficiency = straight_dist / (total_length + 1e-6)

    curvature_vals = compute_curvature(eff_xs, eff_zs)

    # ---------- 6. SOCIAL APPROACH ANGLE ----------
    if start_move_idx >= len(xs)-1:
        social_angle = np.nan
    else:
        # P1 position at start of movement
        P1_X0 = P1_X[start_move_idx]
        P1_Z0 = P1_Z[start_move_idx]

        # R→P1
        R_P1_x = P1_X0 - R_X
        R_P1_z = P1_Z0 - R_Z
        R_P1_angle = np.arctan2(R_P1_x, R_P1_z)

        # newcomer initial direction
        P2_dx = xs[start_move_idx+1] - xs[start_move_idx]
        P2_dz = zs[start_move_idx+1] - zs[start_move_idx]
        P2_angle = np.arctan2(P2_dx, P2_dz)

        diff = abs(P2_angle - R_P1_angle)
        social_angle = min(np.degrees(diff), 360 - np.degrees(diff))

    # ---------- 7. FEATURE DICT ----------
    feats = {
        "speed_mean":      float(np.mean(speed)),
        "speed_max":       float(np.max(speed)),
        "accel_mean_abs":  float(np.mean(np.abs(accel))),
        "accel_max_abs":   float(np.max(np.abs(accel))),

        "dist_R_min":      float(np.min(dist_R)),
        "dist_P1_min":     float(np.min(dist_P1)),
        "dist_R_final":    float(dist_R[arrival_idx]),
        "dist_P1_final":   float(dist_P1[arrival_idx]),

        "path_length_total": float(total_length),
        "path_efficiency":   float(path_efficiency),
        "curvature_mean":    float(np.mean(curvature_vals)),
        "curvature_max":     float(np.max(curvature_vals)),

        "social_approach_angle_deg": float(social_angle),

        "arrival_time_sec": float(eff_frames / fps),
        "total_time_sec":   float(len(xs) / fps)
    }

    return feats
