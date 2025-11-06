import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import cv2
import os

camera_matrices_path = "stereo_camera_matrices.npz"
npzfile = np.load(camera_matrices_path)

K_SIDE = npzfile['arr_0']
DIST_SIDE = npzfile['arr_1']
K_FRONT = npzfile['arr_2']
DIST_FRONT = npzfile['arr_3']
R_m = npzfile['arr_4']
T_m = npzfile['arr_5']

def undistort_points(xy, K, dist):
    xy = np.array(xy, dtype=np.float32).reshape(-1,1,2)
    undist = cv2.undistortPoints(xy, K, dist, P=K)
    return undist.reshape(-1,2)


def generate_trajectories(data_folder, output_folder):
    # Load detected points from CSV files

    cam_side_csv = "p10_01_s_people.csv"
    cam_front_csv = "p10_01_f_people.csv"
    
    # columns: frame, xc, yc
    cam_side = pd.read_csv(os.path.join(data_folder, cam_side_csv), header=0, names=["frame", "xc", "yc"])  
    cam_front = pd.read_csv(os.path.join(data_folder, cam_front_csv), header=0, names=["frame", "xc", "yc"])  

    assert len(cam_side) == len(cam_front), "Side and Front camera data must have the same number of frames"

    valid = ~(cam_side[['xc','yc']].isna().any(axis=1) | cam_front[['xc','yc']].isna().any(axis=1))
    pts_side = undistort_points(cam_side.loc[valid, ['xc','yc']].values, K_SIDE, DIST_SIDE)
    pts_front = undistort_points(cam_front.loc[valid, ['xc','yc']].values, K_FRONT, DIST_FRONT)

    # Camera SIDE treated as reference:

    P_front = K_FRONT @ np.hstack((np.eye(3), np.zeros((3,1))))
    P_side = K_SIDE @ np.hstack((R_m, T_m))

    pts4D = cv2.triangulatePoints(P_front, P_side, pts_front.T, pts_side.T)
    pts3D = (pts4D[:3] / pts4D[3]).T   # convert homogeneous → xyz
    # pts3D contains the world coordinates for every valid frame.

    # Place NaN where no points were originally recorded
    cam_side['X'] = np.nan
    cam_side['Y'] = np.nan
    cam_side['Z'] = np.nan
    cam_side.loc[valid, ['X','Y','Z']] = pts3D

    # cam_side.to_csv("3D_world_coordinates.csv", index=False)
    # cam_side = pd.read_csv("3D_world_coordinates.csv")

    cam_side_valid = cam_side.dropna(subset=['X', 'Y'])

    # Plot X trajectory over time
    plt.figure()
    plt.plot(cam_side_valid['frame'], cam_side_valid['X'])
    plt.xlabel("Frame")
    plt.ylabel("X Position (World Units)")
    plt.title("X Trajectory")

    plt.figure()
    plt.plot(cam_side_valid['frame'], cam_side_valid['Y'])
    plt.xlabel("Frame")
    plt.ylabel("Y Position (World Units)")
    plt.title("Y Trajectory")

    plt.figure()
    plt.plot(cam_side_valid['frame'], cam_side_valid['Z'])
    plt.xlabel("Frame")
    plt.ylabel("Z Position (World Units)")
    plt.title("Z Trajectory")

    plt.show()

if __name__ == "__main__":
    data_folder = "data/people_detection"
    output_folder = "data/trajectories"

    generate_trajectories(data_folder, output_folder)