import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from yunet import YuNet
from collections import defaultdict
from tqdm import tqdm


SCALE = 0.5           # YOLO / YuNet 使用的缩放比例
ORIG_W, ORIG_H = 1920, 1080

FACE_SIM_TH = 0.75      # Threshold for considering two faces as the same (0–1)
MIN_FACE_SIZE = 40      # Ignore faces smaller than this size
JUMP_MAX_DIST = 150     # Anti-jitter: maximum allowed pixel distance from previous center (after scaling)
MISS_MAX_FRAMES_P1 = 50 # After P1 is lost for this many frames, stop forcing position-based matching (prevents reattaching to P2)


def compute_center(x1, y1, x2, y2):
    xc = (x1 + x2) / 2.0
    yc = (y1 + y2) / 2.0
    return xc, yc


def extract_face_feature(face_patch):
    """
    - Convert to grayscale
    - Resize to 64x64
    - Normalize and flatten into a vector
    """
    if face_patch is None or face_patch.size == 0:
        return None
    gray = cv2.cvtColor(face_patch, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64))
    vec = gray.astype(np.float32).reshape(-1)
    vec -= vec.mean()
    norm = np.linalg.norm(vec) + 1e-6
    vec /= norm
    return vec


def cosine_sim(f1, f2):
    if f1 is None or f2 is None:
        return -1.0
    return float(np.dot(f1, f2))


# def process_all_videos_no_swap(
#     videos_folder="data/videos",
#     output_folder="data/people_detection",
#     yolo_model_path="models/yolov8n.pt",
#     yunet_model_path="models/yunet/face_detection_yunet_2023mar.onnx"
# ):
#     os.makedirs(output_folder, exist_ok=True)

#     yolo = YOLO(yolo_model_path)
#     input_w = int(ORIG_W * SCALE)
#     input_h = int(ORIG_H * SCALE)
#     yunet = YuNet(
#         modelPath=yunet_model_path,
#         inputSize=(input_w, input_h),
#         confThreshold=0.6,
#         nmsThreshold=0.3,
#         topK=500,
#         backendId=cv2.dnn.DNN_BACKEND_DEFAULT,
#         targetId=cv2.dnn.DNN_TARGET_CPU,
#     )

#     for filename in sorted(os.listdir(videos_folder)):
#         if not filename.lower().endswith(".mp4"):
#             continue
#         if filename.startswith("p01"):
#             continue

#         video_path = os.path.join(videos_folder, filename)
#         file_id = os.path.splitext(filename)[0]
#         csv_path = os.path.join(output_folder, f"{file_id}_people.csv")

#         if os.path.exists(csv_path):
#             print(f"[SKIP] {csv_path} already exists.")
#             continue

#         cap = cv2.VideoCapture(video_path)
#         total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         print(f"[PROD] Processing {video_path}, frames={total}")

#         p1_feat, p2_feat = None, None
#         p1_center_prev, p2_center_prev = None, None
#         p1_inited, p2_inited = False, False
#         p1_miss = 0

#         frame_idx = 0
#         detections = []  # only P2's (frame, xc, yc)

#         while True:
#             ret, raw = cap.read()
#             if not ret:
#                 break

#             frame = cv2.resize(raw, None, fx=SCALE, fy=SCALE)
#             h_s, w_s = frame.shape[:2]

#             # YOLO 
#             res = yolo(frame, verbose=False)[0]
#             persons = []
#             if res.boxes is not None:
#                 for box in res.boxes:
#                     if int(box.cls[0]) != 0:
#                         continue
#                     x1, y1, x2, y2 = box.xyxy[0].tolist()
#                     cx, cy = compute_center(x1, y1, x2, y2)
#                     area = (x2 - x1) * (y2 - y1)
#                     persons.append({
#                         "bbox": (x1, y1, x2, y2),
#                         "cx": cx,
#                         "cy": cy,
#                         "area": area,
#                         "faces": []
#                     })

#             # YuNet 
#             faces_raw = yunet.infer(frame)
#             face_patches = []
#             face_centers = []

#             if faces_raw is not None:
#                 for f in faces_raw:
#                     x, y, w, h, score = int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[-1])
#                     if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
#                         continue
#                     fx1, fy1, fx2, fy2 = x, y, x + w, y + h
#                     fx1c = max(0, fx1)
#                     fy1c = max(0, fy1)
#                     fx2c = min(w_s - 1, fx2)
#                     fy2c = min(h_s - 1, fy2)
#                     patch = frame[fy1c:fy2c, fx1c:fx2c].copy()
#                     face_patches.append(patch)
#                     fcx, fcy = compute_center(fx1, fy1, fx2, fy2)
#                     face_centers.append((fcx, fcy))

#             # Assign face to person box
#             for fi, (fcx, fcy) in enumerate(face_centers):
#                 for pi, p in enumerate(persons):
#                     x1, y1, x2, y2 = p["bbox"]
#                     if x1 <= fcx <= x2 and y1 <= fcy <= y2:
#                         persons[pi]["faces"].append(fi)
#                         break

#             p1_idx = None
#             p2_idx = None

#             if p1_feat is not None and persons:
#                 best_sim = FACE_SIM_TH
#                 best_idx = None
#                 for pi, p in enumerate(persons):
#                     for fi in p["faces"]:
#                         feat = extract_face_feature(face_patches[fi])
#                         sim = cosine_sim(p1_feat, feat)
#                         if sim > best_sim:
#                             best_sim = sim
#                             best_idx = pi
#                 if best_idx is not None:
#                     p1_idx = best_idx

#             if p1_idx is None and p1_inited and p1_center_prev is not None and persons:
#                 px, py = p1_center_prev
#                 dists = [np.hypot(p["cx"] - px, p["cy"] - py) for p in persons]
#                 best = int(np.argmin(dists))
#                 if dists[best] < JUMP_MAX_DIST and dists[best] < 1e8:
#                     p1_idx = best

#             if not p1_inited and persons:
#                 p1_idx = max(range(len(persons)), key=lambda i: persons[i]["area"])
#                 p1_inited = True

#             if p2_feat is not None and persons:
#                 best_sim = FACE_SIM_TH
#                 best_idx = None
#                 for pi, p in enumerate(persons):
#                     if pi == p1_idx:
#                         continue
#                     for fi in p["faces"]:
#                         feat = extract_face_feature(face_patches[fi])
#                         sim = cosine_sim(p2_feat, feat)
#                         if sim > best_sim:
#                             best_sim = sim
#                             best_idx = pi
#                 if best_idx is not None:
#                     p2_idx = best_idx

#             if p2_idx is None and p2_inited and p2_center_prev is not None and persons:
#                 px, py = p2_center_prev
#                 dists = [np.hypot(p["cx"] - px, p["cy"] - py) for p in persons]
#                 if p1_idx is not None and 0 <= p1_idx < len(dists):
#                     dists[p1_idx] = 1e9
#                 best = int(np.argmin(dists))
#                 if dists[best] < JUMP_MAX_DIST and dists[best] < 1e8:
#                     p2_idx = best

#             if not p2_inited and persons and len(persons) >= 2 and p1_idx is not None:
#                 candidates = [i for i in range(len(persons)) if i != p1_idx]
#                 p2_idx = min(candidates, key=lambda i: persons[i]["area"])
#                 p2_inited = True

#             if p1_idx is not None:
#                 p1_center_prev = (persons[p1_idx]["cx"], persons[p1_idx]["cy"])
#                 p1_miss = 0
#             else:
#                 if p1_inited:
#                     p1_miss += 1
#                     if p1_miss > MISS_MAX_FRAMES_P1:
#                         p1_center_prev = None

#             if p2_idx is not None:
#                 p2_center_prev = (persons[p2_idx]["cx"], persons[p2_idx]["cy"])

#             if p1_idx is not None:
#                 p = persons[p1_idx]
#                 if p["faces"]:
#                     fi = p["faces"][0]
#                     feat = extract_face_feature(face_patches[fi])
#                     if feat is not None:
#                         if p1_feat is None:
#                             p1_feat = feat
#                         else:
#                             p1_feat = 0.9 * p1_feat + 0.1 * feat
#                             p1_feat /= (np.linalg.norm(p1_feat) + 1e-6)

#             if p2_idx is not None:
#                 p = persons[p2_idx]
#                 if p["faces"]:
#                     fi = p["faces"][0]
#                     feat = extract_face_feature(face_patches[fi])
#                     if feat is not None:
#                         if p2_feat is None:
#                             p2_feat = feat
#                         else:
#                             p2_feat = 0.9 * p2_feat + 0.1 * feat
#                             p2_feat /= (np.linalg.norm(p2_feat) + 1e-6)

#             if p2_idx is not None:
#                 cxs, cys = persons[p2_idx]["cx"], persons[p2_idx]["cy"]
#                 cxr, cyr = cxs / SCALE, cys / SCALE
#                 detections.append([frame_idx, cxr, cyr])
#             else:
#                 detections.append([frame_idx, np.nan, np.nan])

#             frame_idx += 1

#         cap.release()

#         df = pd.DataFrame(detections, columns=["frame", "xc", "yc"])
#         df.to_csv(csv_path, index=False)
#         print(f"[SAVED] {csv_path}")


def process_all_videos_no_swap(
    videos_folder="data/videos",
    output_folder="data/people_detection",
    yolo_model_path="models/yolov8n.pt",
    yunet_model_path="models/yunet/face_detection_yunet_2023mar.onnx"
):
    os.makedirs(output_folder, exist_ok=True)

    yolo = YOLO(yolo_model_path)
    input_w = int(ORIG_W * SCALE)
    input_h = int(ORIG_H * SCALE)
    yunet = YuNet(
        modelPath=yunet_model_path,
        inputSize=(input_w, input_h),
        confThreshold=0.6,
        nmsThreshold=0.3,
        topK=500,
        backendId=cv2.dnn.DNN_BACKEND_DEFAULT,
        targetId=cv2.dnn.DNN_TARGET_CPU,
    )

    for filename in sorted(os.listdir(videos_folder)):
        if not filename.lower().endswith(".mp4"):
            continue
        if filename.startswith("p01"):
            continue

        video_path = os.path.join(videos_folder, filename)
        file_id = os.path.splitext(filename)[0]
        csv_path = os.path.join(output_folder, f"{file_id}_people.csv")

        if os.path.exists(csv_path):
            print(f"[SKIP] {csv_path} already exists.")
            continue

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[PROD] Processing {video_path}, frames={total}")

        p1_feat, p2_feat = None, None
        p1_center_prev, p2_center_prev = None, None
        p1_inited, p2_inited = False, False
        p1_miss = 0

        frame_idx = 0
        # Now store both P1 and P2:
        detections = []  # columns: frame, p1_x, p1_y, p2_x, p2_y

        while True:
            ret, raw = cap.read()
            if not ret:
                break

            frame = cv2.resize(raw, None, fx=SCALE, fy=SCALE)
            h_s, w_s = frame.shape[:2]

            # YOLO detections
            res = yolo(frame, verbose=False)[0]
            persons = []
            if res.boxes is not None:
                for box in res.boxes:
                    if int(box.cls[0]) != 0:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx, cy = compute_center(x1, y1, x2, y2)
                    area = (x2 - x1) * (y2 - y1)
                    persons.append({
                        "bbox": (x1, y1, x2, y2),
                        "cx": cx, "cy": cy, 
                        "area": area,
                        "faces": []
                    })

            # YuNet face detection
            faces_raw = yunet.infer(frame)
            face_patches, face_centers = [], []

            if faces_raw is not None:
                for f in faces_raw:
                    x, y, w, h, score = int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[-1])
                    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                        continue
                    fx1, fy1, fx2, fy2 = x, y, x + w, y + h
                    fx1c = max(0, fx1)
                    fy1c = max(0, fy1)
                    fx2c = min(w_s - 1, fx2)
                    fy2c = min(h_s - 1, fy2)
                    patch = frame[fy1c:fy2c, fx1c:fx2c].copy()
                    face_patches.append(patch)
                    fcx, fcy = compute_center(fx1, fy1, fx2, fy2)
                    face_centers.append((fcx, fcy))

            # assign faces to person boxes
            for fi, (fcx, fcy) in enumerate(face_centers):
                for pi, p in enumerate(persons):
                    x1, y1, x2, y2 = p["bbox"]
                    if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                        persons[pi]["faces"].append(fi)
                        break

            p1_idx = None
            p2_idx = None

            # === P1 matching (same as before) ===
            if p1_feat is not None and persons:
                best_sim = FACE_SIM_TH
                best_idx = None
                for pi, p in enumerate(persons):
                    for fi in p["faces"]:
                        feat = extract_face_feature(face_patches[fi])
                        sim = cosine_sim(p1_feat, feat)
                        if sim > best_sim:
                            best_sim = sim
                            best_idx = pi
                if best_idx is not None:
                    p1_idx = best_idx

            if p1_idx is None and p1_inited and p1_center_prev is not None and persons:
                px, py = p1_center_prev
                dists = [np.hypot(p["cx"] - px, p["cy"] - py) for p in persons]
                best = int(np.argmin(dists))
                if dists[best] < JUMP_MAX_DIST and dists[best] < 1e8:
                    p1_idx = best

            if not p1_inited and persons:
                p1_idx = max(range(len(persons)), key=lambda i: persons[i]["area"])
                p1_inited = True

            if p1_idx is not None:
                p1_center_prev = (persons[p1_idx]["cx"], persons[p1_idx]["cy"])
                p1_miss = 0
            else:
                if p1_inited:
                    p1_miss += 1
                    if p1_miss > MISS_MAX_FRAMES_P1:
                        p1_center_prev = None

            # update P1 face feature
            if p1_idx is not None:
                p = persons[p1_idx]
                if p["faces"]:
                    fi = p["faces"][0]
                    feat = extract_face_feature(face_patches[fi])
                    if feat is not None:
                        if p1_feat is None:
                            p1_feat = feat
                        else:
                            p1_feat = 0.9*p1_feat + 0.1*feat
                            p1_feat /= (np.linalg.norm(p1_feat)+1e-6)

            # === P2 matching (same as before) ===
            if p2_feat is not None and persons:
                best_sim = FACE_SIM_TH
                best_idx = None
                for pi, p in enumerate(persons):
                    if pi == p1_idx:
                        continue
                    for fi in p["faces"]:
                        feat = extract_face_feature(face_patches[fi])
                        sim = cosine_sim(p2_feat, feat)
                        if sim > best_sim:
                            best_sim = sim
                            best_idx = pi
                if best_idx is not None:
                    p2_idx = best_idx

            if p2_idx is None and p2_inited and p2_center_prev is not None and persons:
                px, py = p2_center_prev
                dists = [np.hypot(p["cx"] - px, p["cy"] - py) for p in persons]
                if p1_idx is not None and 0 <= p1_idx < len(dists):
                    dists[p1_idx] = 1e9
                best = int(np.argmin(dists))
                if dists[best] < JUMP_MAX_DIST and dists[best] < 1e8:
                    p2_idx = best

            if not p2_inited and persons and len(persons)>=2 and p1_idx is not None:
                candidates = [i for i in range(len(persons)) if i!=p1_idx]
                p2_idx = min(candidates, key=lambda i: persons[i]["area"])
                p2_inited = True

            if p2_idx is not None:
                p2_center_prev = (persons[p2_idx]["cx"], persons[p2_idx]["cy"])

            if p2_idx is not None:
                p = persons[p2_idx]
                if p["faces"]:
                    fi = p["faces"][0]
                    feat = extract_face_feature(face_patches[fi])
                    if feat is not None:
                        if p2_feat is None:
                            p2_feat = feat
                        else:
                            p2_feat = 0.9*p2_feat + 0.1*feat
                            p2_feat /= (np.linalg.norm(p2_feat)+1e-6)

            # === write both P1 and P2 to CSV ===
            p1_x, p1_y = np.nan, np.nan
            p2_x, p2_y = np.nan, np.nan

            if p1_idx is not None:
                px,py = persons[p1_idx]["cx"], persons[p1_idx]["cy"]
                p1_x, p1_y = px / SCALE, py / SCALE

            if p2_idx is not None:
                px,py = persons[p2_idx]["cx"], persons[p2_idx]["cy"]
                p2_x, p2_y = px / SCALE, py / SCALE

            detections.append([frame_idx, p1_x, p1_y, p2_x, p2_y])

            frame_idx += 1

        cap.release()

        # save
        df = pd.DataFrame(detections,
                          columns=["frame","p1_x","p1_y","p2_x","p2_y"])
        df.to_csv(csv_path, index=False)
        print(f"[SAVED] {csv_path}")



if __name__ == "__main__":
    process_all_videos_no_swap(
        videos_folder="data/videos",
        output_folder="data/people_detection",
        yolo_model_path="models/yolov8n.pt",
        yunet_model_path="models/yunet/face_detection_yunet_2023mar.onnx"
    )
