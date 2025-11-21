import cv2
import os

VIDEO_FOLDER = "data/videos"


def get_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps

all_fps = {}

for fname in sorted(os.listdir(VIDEO_FOLDER)):
    if fname.endswith(".mp4"):
        vid_path = os.path.join(VIDEO_FOLDER, fname)
        fps = get_fps(vid_path)
        all_fps[fname] = fps

print("=== FPS of all videos ===")
for k, v in all_fps.items():
    print(f"{k:25s}  FPS = {v}")
