# Modeling Robot Responses to Social Interruptions

This project investigates how people prefer robots to respond when conversations are interrupted, combining trajectory modeling, dialogue generation, and reinforcement learning with human feedback.

- `analyse_videos.py`: Perform people detection with YOLOv8 and extract the position of the right-most person in the video.  

- `calibrate_cameras.py`: Compute the intrinsic and extrensic matrices of each video camera, as well as the rotational and translation matrix between them. These values are required to remove distortion from images and triangulate the Real World coordinates from pixel coordinates. The values are stored in `stereo_camera_matrices.npz`

- `trajectory_analysis.ipynb`: Use this notebook to compute and visualize the walking trajectories.  A Kalman-Filter is applied to remove some of the noise. You can play with this parameter if needed.
