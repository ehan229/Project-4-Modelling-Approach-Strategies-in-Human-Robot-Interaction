# the original version
import os
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from yunet import YuNet
from tqdm import tqdm
import time

def compute_center(x1, y1, x2, y2):
    """Return center (x, y) of a bounding box."""
    xc = (x1 + x2) / 2
    yc = (y1 + y2) / 2
    return xc, yc

def process_videos(videos_folder, output_folder, yolo_model_path, yunet_model_path, display=False):

    frame_size = (1920, 1080)
    scale = 0.5
    yolo_model = YOLO(yolo_model_path)
    yunet_model = YuNet(modelPath=yunet_model_path, inputSize=np.multiply(frame_size, scale).astype(int).tolist())

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # videos = ["p10_01_f.mp4", "p10_01_s.mp4"]
    # for filename in videos:
    # Loop through all files in input folder
    for filename in os.listdir(videos_folder):

        if filename.lower().endswith(".mp4"):
            if filename.startswith("p01"):
                continue

            video_path = os.path.join(videos_folder, filename)
            print(f"Processing video: {video_path}")

            people_output_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_people.csv")
            face_output_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_face.csv")

            if os.path.isfile(people_output_path):
                continue

            cap = cv2.VideoCapture(video_path)
            frame_num = 0
            detections = []

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            xc_prev = None
            yc_prev = None

            jump_threshold = 50  # Maximum allowed change in pixels between frames

            for _ in tqdm(range(total_frames), desc=f"Processing {filename}", unit="frame"):
            # for _ in range(total_frames):
                ret, frame_raw = cap.read()
                frame = cv2.resize(frame_raw, None, fx=scale, fy=scale)
                if not ret:
                    break

                # People detection
                results = yolo_model.track(frame, verbose=False)
                for result in results:
                    num_people = len([1 for b in result.boxes if int(b.cls[0]) == 0])
                    if 0 < num_people <= 2:
                        for box in result.boxes:
                            if int(box.cls[0]) == 0: # Process only People 
                                values = box.xyxy[0].tolist()
                                x1, y1, x2, y2 = list(map(int, values))
                                xc, yc = compute_center(x1, y1, x2, y2)

                                # Once second person is seen, assign coordinates xc_prev and yc_prev
                                if xc_prev is None and yc_prev is None:
                                    if box.id[0] == 2:
                                        xc_prev, yc_prev = xc, yc
                                    else:
                                        xc, yc = np.nan, np.nan
                                else:
                                    # Check that new coordinates don't jump around 就是说检测到的一个物体每帧之间不能跳太远，是个正常的诊断逻辑，问题还是那个id咬死=2的那个逻辑，我现在就想不明白为什么这个逻辑还能跑出来数据
                                    distance = np.sqrt((xc - xc_prev)**2 + (yc - yc_prev)**2)
                                    if distance < jump_threshold:
                                        xc_prev, yc_prev = xc, yc
                                        continue
                                    else:
                                        xc, yc = xc_prev, yc_prev
                                    if display: cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    else:
                        xc, yc = xc_prev, yc_prev

                    detections.append([frame_num, xc, yc])

                    if display:
                        if xc is not None:
                            if not np.isnan(xc):
                                cv2.circle(frame, (int(xc), int(yc)), 20, (0, 255, 0), 2)

                # #Face detection
                # faces = yunet_model.infer(frame)
                # for face in faces:
                #     conf = face[-1]
                #     x1 = face[0].astype(np.int32)
                #     y1 = face[1].astype(np.int32)
                #     x2 = x1 + face[2].astype(np.int32)
                #     y2 = y1 + face[3].astype(np.int32)
                #     xc, yc = compute_center(x1, y1, x2, y2)
                #     if display:
                #         cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                if display:
                    cv2.imshow("Frame", frame)
                    if cv2.waitKey(5) & 0xFF == ord('q'):
                        break
                frame_num += 1

            cap.release()
            if display: cv2.destroyAllWindows()

            df = pd.DataFrame(detections, columns=["frame", "xc", "yc"])
            df.to_csv(people_output_path, index=False)
            print(f"Saved CSV: {people_output_path}")

        # print("Sleep for 1 minutes to cool down machine")
        # time.sleep(60)


if __name__ == "__main__":
    videos_folder = "data/videos"
    output_folder = "data/people_detection"
    yolo_model_path = "models/yolov8n.pt" 
    yunet_model_path = "models/yunet/face_detection_yunet_2023mar.onnx"

    process_videos(videos_folder, output_folder, yolo_model_path, yunet_model_path, display=False)
