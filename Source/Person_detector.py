# Yes. This code usually wirk like object detection, but it is specialized for detecting the “person” class.
# It counts how many persons appear in each frame and creates violation logs only when more than one person is detected, marking it as a “Multiple Person” violation.
# “Person is an object class in YOLO” and “Logs are created selectively based on violations”
from ultralytics import YOLO
import os
import json
import cv2

def detect_persons(frames_dir):
    output_folder = os.path.join(os.path.dirname(frames_dir), "..", "Outputs", "reports")
    output_folder = os.path.abspath(output_folder)

    run_person_detection(
        frames_dir,
        output_folder,
        fps=2,
        violation_threshold=1
    )

    return {"status": "person_detection_done"}

def draw_label(frame, text, x1, y1, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2

    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)

    if y1 - h - 5 < 0:
        y_text = y1 + h + 5
    else:
        y_text = y1 - 5

    cv2.putText(frame, text, (x1, y_text), font, scale, color, thickness)


def run_person_detection(
    frames_folder,
    output_folder,
    fps=2,
    violation_threshold=1 # More than 1 person = violation
):
#"event": "Multiple Persons",
# "frame": "frame_18.jpg",
# "timestamp": 9.0,
# "persons": 2,
# "severity": "Critical"
# So:
# 1 person →  not saved
# 2+ persons →  saved as evidence
    
    # ==============================
    # EVIDENCE FOLDER (FIXED)
    # ==============================
    evidence_root = os.path.join(output_folder, "evidence")
    vis_folder = os.path.join(evidence_root, "multiple_person_frames")

    os.makedirs(vis_folder, exist_ok=True)

    # ==============================
    # LOAD YOLO
    # ==============================
    model = YOLO("yolov8n.pt") # YOLO detects many object classes (person, phone, chair, etc.) But here we are defining only Person class not an ojects. 



    frame_files = sorted([
        f for f in os.listdir(frames_folder)
        if f.endswith(".jpg")
    ])

    frame_duration = 1 / fps

    person_log = []
    violations = []

    for idx, frame_file in enumerate(frame_files):

        frame_path = os.path.join(frames_folder, frame_file)
        frame = cv2.imread(frame_path)
        timestamp = round(idx * frame_duration, 2)

        results = model(frame_path)

        person_count = 0

        for r in results:
            for box in r.boxes:

                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                conf = float(box.conf[0])

                if label == "person":
                    person_count += 1

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    draw_label(
                        frame,
                        f"PERSON {conf:.2f}",
                        x1,
                        y1,
                        (0, 255, 0) 
                    )

        person_log.append({
            "frame": frame_file,
            "timestamp": timestamp,
            "persons": person_count
        })

        # ==============================
        # VIOLATION CHECK
        # ==============================
        if person_count > violation_threshold:

            violations.append({
                "event": "Multiple Persons",
                "frame": frame_file,
                "timestamp": timestamp,
                "persons": person_count,
                "severity": "Critical"
            })

            # SAVE EVIDENCE FRAME
            save_path = os.path.join(vis_folder, frame_file)
            cv2.imwrite(save_path, frame)

    # ==============================
    # SAVE LOGS
    # ==============================
    data_set_dir = os.path.dirname(frames_folder)
    annotations_dir = os.path.join(data_set_dir, "Annotations")
    os.makedirs(annotations_dir, exist_ok=True)

    with open(os.path.join(annotations_dir, "person_count_log.json"), "w") as f:
        json.dump(person_log, f, indent=4)

    with open(os.path.join(annotations_dir, "person_violations.json"), "w") as f:
        json.dump(violations, f, indent=4)

    print("✅ Person detection completed")
    print(f"📁 Logs saved in: {annotations_dir}")
    print(f"⚠ Violations detected: {len(violations)}")
    print(f"📂 Evidence frames saved in: {vis_folder}")



if __name__ == "__main__":

    frames_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Data_Set\Extracted_frames"
    output_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Outputs\reports"

    run_person_detection(
        frames_folder,
        output_folder,
        fps=2,
        violation_threshold=1
    )
# | Action               | All Frames | Only Multi-Person Frames |
# | -------------------- | ---------- | ------------------------ |
# | YOLO inference       | ✅          | ❌                        |
# | Person counting      | ✅          | ❌                        |
# | Person count log     | ✅          | ❌                        |
# | Violation log        | ❌          | ✅                        |
# | Evidence image saved | ❌          | ✅                        |

# This module uses YOLO-based object detection to identify and count persons in each video frame, and it flags, logs, and stores visual evidence only when multiple persons are detected, indicating a critical exam proctoring violation.

