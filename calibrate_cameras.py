# From https://docs.opencv.org/4.10.0/dc/dbb/tutorial_py_calibration.html
# From https://github.com/Haderob/Stereo-Camera-Calibration-with-OpenCV-Detailed-Guide-
import numpy as np
import argparse
import cv2
import os
import glob

CHESS_PATTERN_SIZE = (7,5) #<<<<<<<<<<----------- UPDATE

def calibrate_camera(images_path, camera_name="camera", display=False):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    side_pts = [] # 2d points in image plane.
    front_pts = []
    img_size = (1920, 1080)

    front_imgs = list(sorted(glob.glob(f'{images_path}/front-f*.png')))
    side_imgs = list(sorted(glob.glob(f'{images_path}/side-f*.png')))

    assert len(front_imgs) == len(side_imgs)

    if not front_imgs or not side_imgs:
        print("No images found!")
        return 0

    for side_img_path, front_img_path in zip(front_imgs, side_imgs):
        side_img = cv2.imread(side_img_path)
        front_img = cv2.imread(front_img_path)

        side_gray = cv2.cvtColor(side_img, cv2.COLOR_BGR2GRAY)
        front_gray = cv2.cvtColor(front_img, cv2.COLOR_BGR2GRAY)


        if img_size is None:
            img_size = (side_gray.shape[1], side_gray.shape[0])

        # Detect chessboard corners
        ret_side, corners_side = cv2.findChessboardCorners(side_gray, CHESS_PATTERN_SIZE)
        ret_front, corners_front = cv2.findChessboardCorners(front_gray, CHESS_PATTERN_SIZE)

        # Handle successful corner detection
        if ret_side:
            corners_side = cv2.cornerSubPix(side_gray, corners_side, (10, 10), (-1, -1), criteria)
            print(f"Success: {side_img_path}")
        else:
            print(f"Failed to find chessboard corners in: {side_img_path}")

        if ret_front:
            corners_front = cv2.cornerSubPix(front_gray, corners_front, (10, 10), (-1, -1), criteria)
            print(f"Success: {front_img_path}")
        else:
            print(f"Failed to find chessboard corners in: {front_img_path}")

        side_pts.append(corners_side)
        front_pts.append(corners_front)

    # 3d point in real world space
    square_size = 0.046   # meter
    pattern_points = np.zeros((np.prod(CHESS_PATTERN_SIZE), 3), np.float32)
    pattern_points[:, :2] = np.indices(CHESS_PATTERN_SIZE).T.reshape(-1, 2) * square_size
    pattern_points = [pattern_points] * len(side_imgs)

    err, K_front, D_front, K_side, D_side, R_m, T_m, E_m, F_m = cv2.stereoCalibrate(pattern_points, 
                                                                            front_pts, 
                                                                            side_pts, 
                                                                            None, None, None, None, 
                                                                            img_size, 
                                                                            flags=0)


    camera_matrices_path = f"{camera_name}_matrices.npz"
    np.savez(camera_matrices_path, K_front, D_front, K_side, D_side, R_m, T_m)

    # Load matrices
    npzfile = np.load(camera_matrices_path)
    print("Arrays in file: ", npzfile.files)

    K_front = npzfile['arr_0']
    D_front = npzfile['arr_1']
    K_side = npzfile['arr_2']
    D_side = npzfile['arr_3']
    R_m = npzfile['arr_4']
    T_m = npzfile['arr_5']

if __name__ == "__main__":

    image_folder = "data/calibration_images"
    calibrate_camera(images_path=image_folder, camera_name="stereo_camera", display=False)