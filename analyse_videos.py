import os
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from yunet import YuNet
from tqdm import tqdm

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

    videos = ["p10_01_f.mp4", "p10_01_s.mp4"]
    for filename in videos:

    # Loop through all files in input folder
    # for filename in os.listdir(videos_folder):
        if filename.lower().endswith(".mp4"):
            if filename.startswith("p01"):
                continue

            video_path = os.path.join(videos_folder, filename)
            print(f"Processing video: {video_path}")

            people_output_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_people.csv")
            face_output_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_face.csv")

            cap = cv2.VideoCapture(video_path)
            frame_num = 0
            detections = []

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            for _ in tqdm(range(total_frames), desc=f"Processing {filename}", unit="frame"):
                ret, frame_raw = cap.read()
                frame = cv2.resize(frame_raw, None, fx=scale, fy=scale)
                if not ret:
                    break

                # People detection
                results = yolo_model.track(frame, verbose=False)
                for result in results:
                    num_people = len([1 for b in result.boxes if int(b.cls[0]) == 0])
                    if num_people > 1:
                        for box in result.boxes:
                            if int(box.cls[0]) == 0: #filter only people in the frame
                            # if yolo_model.names[cls_id].lower() == "person": 
                                track_id = int(box.id[0])
                                conf = box.conf[0]
                                values = box.xyxy[0].tolist()
                                x1, y1, x2, y2 = list(map(int, values))
                                xc, yc = compute_center(x1, y1, x2, y2)
                                if track_id != 1:
                                    detections.append([frame_num, xc, yc])

                                if display:
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    else:
                        detections.append([frame_num, np.nan, np.nan])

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


if __name__ == "__main__":
    videos_folder = "data/videos"
    output_folder = "data/people_detection"
    yolo_model_path = "models/yolov8n.pt" 
    yunet_model_path = "models/yunet/face_detection_yunet_2023mar.onnx"

    process_videos(videos_folder, output_folder, yolo_model_path, yunet_model_path, display=False)
