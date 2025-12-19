import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load camera matrices
camera_matrices_path = "stereo_camera_matrices.npz"
npzfile = np.load(camera_matrices_path)

K_SIDE = npzfile['arr_0']
DIST_SIDE = npzfile['arr_1']
K_FRONT = npzfile['arr_2']
DIST_FRONT = npzfile['arr_3']
R_m = npzfile['arr_4']
T_m = npzfile['arr_5']

def undistort_points(xy, K, dist):
    '''Return undistorted points using camera parameters'''
    xy = np.array(xy, dtype=np.float32).reshape(-1,1,2)
    undist = cv2.undistortPoints(xy, K, dist, P=K)
    return undist.reshape(-1,2)

def apply_2d_kalman(points, proc_noise_coef=0.0001, meas_noise_coef=10000):
    kalman = cv2.KalmanFilter(4, 2)  # 4 state variables (x,y and velocities), 2 measurements (x,y)
    kalman.measurementMatrix = np.array([[1,0,0,0],
                                       [0,1,0,0]], np.float32)
    kalman.transitionMatrix = np.array([[1,0,1,0],
                                       [0,1,0,1],
                                       [0,0,1,0],
                                       [0,0,0,1]], np.float32)
    kalman.processNoiseCov = np.eye(4, dtype=np.float32) * proc_noise_coef
    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * np.float32(meas_noise_coef) # the original code is float64, which causes type error

    # Initialize
    kalman.statePre = np.array([[points[0,0]], [points[0,1]], [0], [0]], np.float32)
    kalman.statePost = kalman.statePre.copy()

    filtered_points = np.zeros_like(points)
    for i in range(len(points)):
        prediction = kalman.predict()
        measurement = np.array([points[i]], dtype=np.float32).T
        print("points[i]:", points[i], points[i].dtype)
        print("measurement:", measurement.shape, measurement.dtype)
        print("measurementMatrix:", kalman.measurementMatrix.shape, kalman.measurementMatrix.dtype)
        print("transitionMatrix:", kalman.transitionMatrix.shape, kalman.transitionMatrix.dtype)
        print("processNoiseCov:", kalman.processNoiseCov.shape, kalman.processNoiseCov.dtype)
        print("measurementNoiseCov:", kalman.measurementNoiseCov.shape, kalman.measurementNoiseCov.dtype)
        print("statePre:", kalman.statePre.shape, kalman.statePre.dtype)
        print("statePost:", kalman.statePost.shape, kalman.statePost.dtype)
        correction = kalman.correct(measurement)
        filtered_points[i] = correction[:2].flatten()
    
    return filtered_points

def apply_3d_kalman(pts3D, proc_noise_coef=0.001, meas_noise_coef=0.1):
    # Apply Kalman filter to smooth the 3D trajectories
    # 6 state variables (x,y,z and their velocities), 3 measurements (x,y,z)
    kalman = cv2.KalmanFilter(6, 3)  
    kalman.measurementMatrix = np.array([[1,0,0,0,0,0],
                                       [0,1,0,0,0,0],
                                       [0,0,1,0,0,0]], np.float32)
    kalman.transitionMatrix = np.array([[1,0,0,1,0,0],
                                      [0,1,0,0,1,0],
                                      [0,0,1,0,0,1],
                                      [0,0,0,1,0,0],
                                      [0,0,0,0,1,0],
                                      [0,0,0,0,0,1]], np.float32)
    kalman.processNoiseCov = np.eye(6, dtype=np.float32) * proc_noise_coef
    kalman.measurementNoiseCov = np.eye(3, dtype=np.float32) * meas_noise_coef


    
    # Initialize
    kalman.statePre = np.array([[pts3D[0,0]], [pts3D[0,1]], [pts3D[0,2]], [0], [0], [0]], np.float32)
    kalman.statePost = kalman.statePre.copy()
    
    filtered_pts3D = np.zeros_like(pts3D)
    for i in range(len(pts3D)):
        prediction = kalman.predict()
        measurement = np.array([pts3D[i]], dtype=np.float32).T
        correction = kalman.correct(measurement)
        filtered_pts3D[i] = correction[:3].flatten()

    return filtered_pts3D

def process_2d_data(participant, data_folder, filtered_data_folder, p_coef=0.0001, m_coef=10000, save=False):
    # Load data files
    cam_side_csv = f"{participant}_side_people.csv"
    cam_front_csv = f"{participant}_front_people.csv"
    
    cam_side = pd.read_csv(os.path.join(data_folder, cam_side_csv), header=0, names=["frame", "p1_x", "p1_y", "p2_x", "p2_y"])
    cam_front = pd.read_csv(os.path.join(data_folder, cam_front_csv), header=0, names=["frame", "p1_x", "p1_y", "p2_x", "p2_y"])
    
    assert len(cam_side) == len(cam_front), "Side and Front camera data must have the same number of frames"
    
    valid = ~(cam_side[['p1_x','p1_y', 'p2_x', 'p2_y']].isna().any(axis=1) | cam_front[['p1_x','p1_y', 'p2_x', 'p2_y']].isna().any(axis=1))
    
    # Smooth data points for P1 and P2
    pts_side_p1 = undistort_points(cam_side.loc[valid, ['p1_x','p1_y']].values, K_SIDE, DIST_SIDE)
    pts_side_p1_filtered = apply_2d_kalman(pts_side_p1, proc_noise_coef=p_coef, meas_noise_coef=m_coef)
    
    pts_front_p1 = undistort_points(cam_front.loc[valid, ['p1_x','p1_y']].values, K_FRONT, DIST_FRONT)
    pts_front_p1_filtered = apply_2d_kalman(pts_front_p1, proc_noise_coef=p_coef, meas_noise_coef=m_coef)
    
    pts_side_p2 = undistort_points(cam_side.loc[valid, ['p2_x','p2_y']].values, K_SIDE, DIST_SIDE)
    pts_side_p2_filtered = apply_2d_kalman(pts_side_p2, proc_noise_coef=p_coef, meas_noise_coef=m_coef)
    
    pts_front_p2 = undistort_points(cam_front.loc[valid, ['p2_x','p2_y']].values, K_FRONT, DIST_FRONT)
    pts_front_p2_filtered = apply_2d_kalman(pts_front_p2, proc_noise_coef=p_coef, meas_noise_coef=m_coef)
    
    # Save filtered data if requested
    if save:
        side_filtered_df = cam_side.copy()
        front_filtered_df = cam_front.copy()
        
        side_filtered_df.loc[valid, ['p1_x', 'p1_y']] = pts_side_p1_filtered
        side_filtered_df.loc[valid, ['p2_x', 'p2_y']] = pts_side_p2_filtered
        
        front_filtered_df.loc[valid, ['p1_x', 'p1_y']] = pts_front_p1_filtered
        front_filtered_df.loc[valid, ['p2_x', 'p2_y']] = pts_front_p2_filtered
        
        side_filtered_df.to_csv(os.path.join(filtered_data_folder, f"{participant}_side_filtered.csv"), index=False)
        front_filtered_df.to_csv(os.path.join(filtered_data_folder, f"{participant}_front_filtered.csv"), index=False)

    return pts_side_p1, pts_side_p1_filtered, pts_front_p1, pts_front_p1_filtered, pts_side_p2, pts_side_p2_filtered, pts_front_p2, pts_front_p2_filtered


def plot_2D_data(pts_side, pts_side_filtered, pts_front, pts_front_filtered):

    # Plot results
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Side camera plots
    ax1.plot(range(len(pts_side)), pts_side[:,0], 'b-', label='Original')
    ax1.plot(range(len(pts_side_filtered)), pts_side_filtered[:,0], 'r-', label='Filtered')
    ax1.set_title('Side Camera - X Coordinate')
    ax1.legend()
    
    ax2.plot(range(len(pts_side)), pts_side[:,1], 'b-', label='Original')
    ax2.plot(range(len(pts_side_filtered)), pts_side_filtered[:,1], 'r-', label='Filtered')
    ax2.set_title('Side Camera - Y Coordinate')
    ax2.legend()
    
    # Front camera plots
    ax3.plot(range(len(pts_front)), pts_front[:,0], 'b-', label='Original')
    ax3.plot(range(len(pts_front_filtered)), pts_front_filtered[:,0], 'r-', label='Filtered')
    ax3.set_title('Front Camera - X Coordinate')
    ax3.legend()
    
    ax4.plot(range(len(pts_front)), pts_front[:,1], 'b-', label='Original')
    ax4.plot(range(len(pts_front_filtered)), pts_front_filtered[:,1], 'r-', label='Filtered')
    ax4.set_title('Front Camera - Y Coordinate')
    ax4.legend()
    
    plt.tight_layout()
    plt.show()

# def process_3d_data(participant, data_folder, filtered_data_folder, p_coef_3d=0.001, m_coef_3d=0.1, save=True):
#     # Load filtered data if available, otherwise use original data
#     if os.path.exists(os.path.join(filtered_data_folder, f"{participant}_side_filtered.csv")):
#         cam_side = pd.read_csv(os.path.join(filtered_data_folder, f"{participant}_side_filtered.csv"))
#         cam_front = pd.read_csv(os.path.join(filtered_data_folder, f"{participant}_front_filtered.csv"))
#     else:
#         cam_side = pd.read_csv(os.path.join(data_folder, f"{participant}_side_people.csv"))
#         cam_front = pd.read_csv(os.path.join(data_folder, f"{participant}_front_people.csv"))
    
#     # Get valid points
#     valid = ~(cam_side[['xc','yc']].isna().any(axis=1) | cam_front[['xc','yc']].isna().any(axis=1))
    
#     if not valid.any():
#         print("No valid points found in the data")
#         return
    
#     # Get points and undistort
#     pts_side = undistort_points(cam_side.loc[valid, ['xc','yc']].values, K_SIDE, DIST_SIDE)
#     pts_front = undistort_points(cam_front.loc[valid, ['xc','yc']].values, K_FRONT, DIST_FRONT)
    
#     # Set up camera matrices for triangulation, use front camera as origin. 
#     P_front = K_FRONT @ np.hstack((np.eye(3), np.zeros((3,1))))
#     P_side = K_SIDE @ np.hstack((R_m, T_m))
    
#     pts4D = cv2.triangulatePoints(P_front, P_side, pts_front.T, pts_side.T)
#     pts3D_original = (pts4D[:3] / pts4D[3]).T

#     # ------------------- 步骤 3: 3D 卡尔曼滤波 (新增) -------------------
#     pts3D_filtered = apply_3d_kalman(pts3D_original, 
#                                      proc_noise_coef=p_coef_3d, 
#                                      meas_noise_coef=m_coef_3d)
    
#     df_3d = pd.DataFrame(pts3D_filtered, columns=['X', 'Y', 'Z'])
#     df_3d['frame'] = cam_front.loc[valid, 'frame'].values

#     # 保存滤波后的 3D 数据
#     if save:
#         output_path = os.path.join(filtered_data_folder, f"{participant}_3d_filtered.csv")
#         df_3d.to_csv(output_path, index=False)
#         print(f"Filtered 3D trajectory successfully saved to {output_path}")

#     return df_3d



def process_3d_data(participant, data_folder, filtered_data_folder, save=True):
    # ---- Step 1: Load 2D filtered data if available ----
    side_filt_path = os.path.join(filtered_data_folder, f"{participant}_side_filtered.csv")
    front_filt_path = os.path.join(filtered_data_folder, f"{participant}_front_filtered.csv")

    if os.path.exists(side_filt_path) and os.path.exists(front_filt_path):
        cam_side = pd.read_csv(side_filt_path)
        cam_front = pd.read_csv(front_filt_path)
    else:
        cam_side = pd.read_csv(os.path.join(data_folder, f"{participant}_side_people.csv"))
        cam_front = pd.read_csv(os.path.join(data_folder, f"{participant}_front_people.csv"))
    
    # ---- Step 2: Identify valid rows (no NaN) ----
    valid = ~(cam_side[['p1_x','p1_y', 'p2_x', 'p2_y']].isna().any(axis=1) |
              cam_front[['p1_x','p1_y', 'p2_x', 'p2_y']].isna().any(axis=1))
    
    if not valid.any():
        print("No valid points found in the data.")
        return None
    
    # ---- Step 3: Undistort 2D points for P1 and P2 ----
    pts_side_p1 = undistort_points(cam_side.loc[valid, ['p1_x','p1_y']].values, K_SIDE, DIST_SIDE)
    pts_front_p1 = undistort_points(cam_front.loc[valid, ['p1_x','p1_y']].values, K_FRONT, DIST_FRONT)
    
    pts_side_p2 = undistort_points(cam_side.loc[valid, ['p2_x','p2_y']].values, K_SIDE, DIST_SIDE)
    pts_front_p2 = undistort_points(cam_front.loc[valid, ['p2_x','p2_y']].values, K_FRONT, DIST_FRONT)
    
    # ---- Step 4: Triangulate for P1 and P2 ----
    P_front = K_FRONT @ np.hstack((np.eye(3), np.zeros((3,1))))
    P_side  = K_SIDE  @ np.hstack((R_m, T_m))

    # Triangulate P1
    pts4D_p1 = cv2.triangulatePoints(P_front, P_side, pts_front_p1.T, pts_side_p1.T)
    pts3D_p1 = (pts4D_p1[:3] / pts4D_p1[3]).T   # convert from homogeneous
    
    # Triangulate P2
    pts4D_p2 = cv2.triangulatePoints(P_front, P_side, pts_front_p2.T, pts_side_p2.T)
    pts3D_p2 = (pts4D_p2[:3] / pts4D_p2[3]).T   # convert from homogeneous
    
    # ---- Step 5: Save to dataframe ----
    df_3d_p1 = pd.DataFrame(pts3D_p1, columns=['X', 'Y', 'Z'])
    df_3d_p1['frame'] = cam_front.loc[valid, 'frame'].values
    
    df_3d_p2 = pd.DataFrame(pts3D_p2, columns=['X', 'Y', 'Z'])
    df_3d_p2['frame'] = cam_front.loc[valid, 'frame'].values

    # ---- Step 6: Save CSV ----
    if save:
        output_path_p1 = os.path.join(filtered_data_folder, f"{participant}_3d_p1_nofilter.csv")
        df_3d_p1.to_csv(output_path_p1, index=False)
        
        output_path_p2 = os.path.join(filtered_data_folder, f"{participant}_3d_p2_nofilter.csv")
        df_3d_p2.to_csv(output_path_p2, index=False)
        
        print(f"3D trajectory for P1 saved to: {output_path_p1}")
        print(f"3D trajectory for P2 saved to: {output_path_p2}")

    return df_3d_p1, df_3d_p2




def plot_3d_data(df_3d, participant):
    # Plot X-Z trajectory
    plt.figure(figsize=(6, 6))
    plt.plot(df_3d['Z'], df_3d['X'], 'b-')
    plt.plot(df_3d['Z'].iloc[0], df_3d['X'].iloc[0], 'go', label='Start')
    plt.plot(df_3d['Z'].iloc[-1], df_3d['X'].iloc[-1], 'ro', label='End')
    
    # Add circle at camera position
    circle = plt.Circle((1.978, -0.322), 0.46, color='k', fill=False) # (43, -7), 10 before scaling
    plt.gca().add_artist(circle)

    plt.axis('equal')
    plt.grid(True)
    plt.xlabel('Z Position (World Units)')
    plt.ylabel('X Position (World Units)')
    plt.title(f'X-Z Trajectory for {participant}')
    plt.legend()
    plt.show()

