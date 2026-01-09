## Project Overview
This project implements a vision-based analysis pipeline for human approach behavior toward a robot, focusing on how time pressure influences approach dynamics and proxemic outcomes.
Using synchronized multi-view video, the pipeline reconstructs 3D trajectories of human participants and extracts both frame-level kinematic features and trial-level phase descriptors for behavioral analysis.

## Repository Structure
.
├── data/
│   ├── calibration_images/        # Camera calibration images
│   ├── people_detection/          # Raw 2D detections (before filtering)
│   ├── people_detection_filtered/ # Filtered / smoothed detections
│   └── videos/                    # Raw experiment videos
│
├── models/
│   ├── yunet/
│   │   └── face_detection_yunet_2023mar.onnx
│   └── yolov8n.pt                 # YOLOv8 model for person detection
│
├── output/
│   ├── trajectories/              # Reconstructed 3D trajectories
│   ├── approach_dynamics_all.csv  # Frame-level approach dynamics (raw)
│   ├── approach_dynamics_clean.csv# Cleaned & smoothed frame-level data
│   └── phase_level_features.csv   # Trial-level phase features
│
├── test/                          # (purpose to be clarified)
│
├── analyse_videos.py              # Main video analysis script
├── analyse_videos_v0.py           # Earlier / deprecated version
├── analyse_test.ipynb             # Exploratory analysis notebook
├── analysis_pipeline.ipynb        # Full analysis pipeline notebook
├── trajectory_pipeline.ipynb      # 2D → 3D trajectory reconstruction
│
├── calibrate_cameras.py           # Stereo camera calibration
├── utils.py                       # Shared utility functions
├── yunet.py                       # YuNet face detection wrapper
│
├── stereo_camera_matrices.npz     # Saved calibration parameters
├── requirements.txt               # Python dependencies
├── README.md
└── Projectlog.txt                 # Development log


## Pipeline Summary
### 1. Camera Calibration
Stereo cameras are calibrated using calibration images to obtain intrinsic and extrinsic parameters.
    - Script: calibrate_cameras.py
    - Output: stereo_camera_matrices.npz

### 2. Person Detection & Tracking
Human participants are detected in synchronized camera views using YOLOv8, with optional face detection via YuNet.
    - Models:
        - models/yolov8n.pt
        - models/yunet/face_detection_yunet_2023mar.onnx
    - Outputs:
        - Raw detections → data/people_detection/
        - Filtered detections → data/people_detection_filtered/

### 3. 3D Trajectory Reconstruction
2D detections from both cameras are aligned and triangulated into 3D trajectories.
    - Notebook: trajectory_pipeline.ipynb
    - Output: output/trajectories/

### 4. Frame-level Approach Dynamics
From reconstructed 3D trajectories, frame-level approach dynamics are computed, including:
    - Distance to robot and to another human
    - Radial velocity and acceleration
    - Smoothed kinematic signals
    - Within-trial approach labeling
    - Output:
        - output/approach_dynamics_all.csv
        - output/approach_dynamics_clean.csv

### 5. Phase-level Feature Extraction
Approach phases are summarized into interpretable trial-level features, such as:
    - Approach onset and duration
    - Mean radial velocity during approach
    - Minimum and final stable distance to the robot
    - Social approach angle
    - Output:
        - output/phase_level_features.csv

## Analysis & Visualization
    - analysis_pipeline.ipynb: End-to-end feature extraction and analysis
    - analyse_test.ipynb: Exploratory analysis and sanity checks

## Requirements
