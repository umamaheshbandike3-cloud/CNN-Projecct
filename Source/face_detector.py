# # Here we are detecting wheter a face is presence or missing on top of existed video frames.
# # After analysing done those frames which are countinuouslly absence long time those are suspicious behaviour if face is missing for too long.
# # Those images are saved automatically as evidence images of suspicious absence.

# import cv2
# import os
# import json # The images we are processing and detecting and final output we are saving it into a json formate not in csv, excell, or text. because it is a structured and more accurate

# def detect_faces(frames_dir):
#     """
#     FastAPI wrapper
#     """
#     model_dir = os.path.join(os.path.dirname(frames_dir), "..", "models")
#     model_dir = os.path.abspath(model_dir)

#     output_folder = os.path.join(os.path.dirname(frames_dir), "..", "Outputs", "reports")
#     output_folder = os.path.abspath(output_folder)

#     run_face_detection_dnn(
#         frames_dir,
#         model_dir,
#         output_folder,
#         fps=2,
#         absence_threshold=3
#     )

#     return {"status": "face_detection_done"}
# def run_face_detection_dnn(
#     frames_folder, # 
#     model_dir,
#     output_folder,
#     fps=2,
#     absence_threshold=3,
#     conf_threshold=0.5
# ):

#     os.makedirs(output_folder, exist_ok=True)

#     # ---------- Evidence folder (ONLY MISSING) ----------
#     evidence_root = os.path.join(output_folder, "evidence")
#     missing_dir = os.path.join(evidence_root, "face_missing")
#     present_dir = os.path.join(evidence_root, "face_present")
#     os.makedirs(missing_dir, exist_ok=True)
#     os.makedirs(present_dir, exist_ok=True)

#     # Load DNN face detector
#     prototxt_path = os.path.join(model_dir, "deploy.prototxt")
#     model_path = os.path.join(model_dir, "res10_300x300_ssd_iter_140000.caffemodel") # restnet is the back bon of SSD
#     #res10          10-layer residual-style backbone
#     #300x300        Input image size
#     #ssd            Single Shot Detector
#     #iter_140000    Training iterations
    
#     net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

#     frame_files = sorted([
#         f for f in os.listdir(frames_folder)
#         if f.endswith(".jpg")
#     ])

#     frame_duration = 1 / fps

#     current_status = None
#     block_start_time = 0
#     block_start_frame = None

#     summary_log = []
#     suspicious_events = []

#     for idx, frame_file in enumerate(frame_files):

#         frame_path = os.path.join(frames_folder, frame_file)
#         frame = cv2.imread(frame_path)
#         (h, w) = frame.shape[:2]

#         blob = cv2.dnn.blobFromImage(
#             frame,
#             1.0,
#             (300, 300), # Input Shape of each Frame
#             (104.0, 177.0, 123.0) # this are the BGR mean values 
#         )
# # BlobfromImage his function performs preprocessing. It does 5 things: 1.Resize 2. Scale 3. Mean Substraction 4. Channel Swap And 5. Add Batch Dimension.

#         net.setInput(blob)
#         detections = net.forward()

#         face_found = False

#         for i in range(detections.shape[2]):
#             confidence = detections[0, 0, i, 2]
# # For OpenCV DNN SSD face detector, the output shape is:(1, 1, N, 7) 
# # 1 → batch size  
# # 1 → number of classes (face)
# # N → number of detected objects
# # 7 → detection details
# # If 3 faces were detected:   detections.shape = (1, 1, 3, 7)
# # confidence = detections[0, 0, i, 2] detections[batch, class, detection_index, value_index] 
# # confidence = 0.87 (87% sure this is a face)
#             if confidence > conf_threshold:
#                 face_found = True
#                 break
# # conf_threshold = 0.5 If confidence > 50% We accept it as a valid face
#         timestamp = round(idx * frame_duration, 2)
#         status = "Present" if face_found else "Absent"

#         # ---------- SAVE ONLY MISSING FRAME ----------
#         if not face_found:
#             vis_frame = frame.copy()
#             cv2.putText(
#                 vis_frame,
#                 "Face Missing",
#                 (20, 30),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.7,
#                 (0, 0, 255),
#                 2
#             )
#             cv2.imwrite(os.path.join(missing_dir, frame_file), vis_frame)
#         else:
#             # Save one representative present frame (start of present block)
#             vis_frame = frame.copy()
#             cv2.putText(
#                 vis_frame,
#                 "Face Present",
#                 (20, 30),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.7,
#                 (0, 255, 0),
#                 2
#             )
#             # write present frames only when they start a block to avoid duplicates
#             # we'll control actual saving when block starts below

#         if current_status is None:
#             current_status = status
#             block_start_time = timestamp
#             block_start_frame = frame_file

#             # Save the start frame for the initial block
#             if status == "Absent":
#                 # already saved above per-frame; ensure a copy exists in missing_dir
#                 try:
#                     cv2.imwrite(os.path.join(missing_dir, block_start_frame), frame)
#                 except Exception:
#                     pass
#             else:
#                 try:
#                     cv2.imwrite(os.path.join(present_dir, block_start_frame), frame)
#                 except Exception:
#                     pass

#         elif status != current_status:
#             block_end_time = timestamp
#             duration = round(block_end_time - block_start_time, 2)

#             # Use block_start_frame as representative frame for this block
#             rep_frame = block_start_frame if block_start_frame is not None else frame_file

#             summary_log.append({
#                 "frame": rep_frame,
#                 "status": current_status,
#                 "start_time": block_start_time,
#                 "end_time": block_end_time,
#                 "duration": duration
#             })

#             if current_status == "Absent" and duration >= absence_threshold:
#                 suspicious_events.append({
#                     "frame": frame_file,
#                     "event": "face_missing",
#                     "start_time": block_start_time,
#                     "end_time": block_end_time,
#                     "duration": duration,
#                     "severity": "medium"
#                 })
#             # switch block
#             current_status = status
#             block_start_time = timestamp
#             block_start_frame = frame_file

#             # Save the start frame for the new block
#             try:
#                 if status == "Absent":
#                     cv2.imwrite(os.path.join(missing_dir, block_start_frame), frame)
#                 else:
#                     cv2.imwrite(os.path.join(present_dir, block_start_frame), frame)
#             except Exception:
#                 pass

#     # After loop, close the final block
#     if current_status is not None:
#         block_end_time = round(len(frame_files) * frame_duration - frame_duration, )
#         duration = round(block_end_time - block_start_time, 2)
#         rep_frame = block_start_frame if block_start_frame is not None else (frame_files[-1] if frame_files else None)
#         if rep_frame:
#             summary_log.append({
#                 "frame": rep_frame,
#                 "status": current_status,
#                 "start_time": block_start_time,
#                 "end_time": block_end_time,
#                 "duration": duration
#             })

#         if current_status == "Absent" and duration >= absence_threshold:
#             suspicious_events.append({
#                 "frame": rep_frame,
#                 "event": "face_missing",
#                 "start_time": block_start_time,
#                 "end_time": block_end_time,
#                 "duration": duration,
#                 "severity": "medium"
#             })

#     # Save logs
#     # ---------- Annotations folder (JSON logs) ----------
#     data_set_dir = os.path.dirname(frames_folder)
#     annotations_dir = os.path.join(data_set_dir, "Annotations")

#     os.makedirs(annotations_dir, exist_ok=True)

#     with open(os.path.join(annotations_dir, "face_presence_summary.json"), "w") as f:
#         json.dump(summary_log, f, indent=4)

#     with open(os.path.join(annotations_dir, "face_suspicious_events.json"), "w") as f:
#         json.dump(suspicious_events, f, indent=4)

#     print("✅ DNN Face detection completed")
#     print(f"📁 Logs saved in: {annotations_dir}")
#     print(f"⚠ Suspicious events: {len(suspicious_events)}")
#     print(f"📂 Face-missing frames saved in: {missing_dir}")


# if __name__ == "__main__":

#     frames_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Data_Set\Extracted_frames"
#     model_dir = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\models"

#     output_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Outputs\reports"

#     run_face_detection_dnn(
#         frames_folder,
#         model_dir,
#         output_folder,
#         fps=2,
#         absence_threshold=5
#     )
# Face Presence / Absence Detection with Correct Absence Start Tracking

import cv2
import os
import json


def run_face_detection_dnn(
    frames_folder,
    model_dir,
    output_folder,
    fps=2,
    absence_threshold=3,
    conf_threshold=0.5
):

    os.makedirs(output_folder, exist_ok=True)

    # ---------- Evidence folder (ONLY MISSING) ----------
    evidence_root = os.path.join(output_folder, "evidence")
    missing_dir = os.path.join(evidence_root, "face_missing")
    os.makedirs(missing_dir, exist_ok=True)

    # Load DNN face detector
    prototxt_path = os.path.join(model_dir, "deploy.prototxt")
    model_path = os.path.join(model_dir, "res10_300x300_ssd_iter_140000.caffemodel")

    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

    frame_files = sorted([
        f for f in os.listdir(frames_folder)
        if f.endswith(".jpg")
    ])

    frame_duration = 1 / fps

    current_status = None
    block_start_time = 0

    summary_log = []
    suspicious_events = []

    for idx, frame_file in enumerate(frame_files):

        frame_path = os.path.join(frames_folder, frame_file)
        frame = cv2.imread(frame_path)
        (h, w) = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )

        net.setInput(blob)
        detections = net.forward()

        face_found = False

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > conf_threshold:
                face_found = True
                break

        timestamp = round(idx * frame_duration, 2)
        status = "Present" if face_found else "Absent"

        # ---------- SAVE ONLY MISSING FRAME ----------
        if not face_found:
            vis_frame = frame.copy()
            cv2.putText(
                vis_frame,
                "Face Missing",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
            cv2.imwrite(os.path.join(missing_dir, frame_file), vis_frame)
             # ---------- INITIALIZE FIRST BLOCK ----------
        if current_status is None:
            current_status = status
            block_start_time = timestamp

        elif status != current_status:
            block_end_time = timestamp
            duration = round(block_end_time - block_start_time, 2)
     
            summary_log.append({
                "status": current_status,
                "start_time": block_start_time,
                "end_time": block_end_time,
                "duration": duration
            })
        
            if current_status == "Absent" and duration >= absence_threshold:

                risk = "High" if duration > 5 else "Medium"

                suspicious_events.append({
                    "event": "Face Missing",
                    "start_time": block_start_time,
                    "end_time": block_end_time,
                    "duration": duration,
                    "risk": risk
                })

            current_status = status
            block_start_time = timestamp    

    if current_status is not None:

        final_timestamp = round(len(frame_files) * frame_duration, 2)
        duration = round(final_timestamp - block_start_time, 2)

        summary_log.append({
            "status": current_status,
            "start_time": block_start_time,
            "end_time": final_timestamp,
            "duration": duration
        })
        if current_status == "Absent" and duration >= absence_threshold:
                risk = "High" if duration > 5 else "Medium"
                suspicious_events.append({
                    "event": "Face Missing",
                    "start_time": block_start_time,
                    "end_time": final_timestamp,
                    "duration": duration,
                    "risk": risk
                })

     # ---------- Annotations folder (JSON logs) ----------
    data_set_dir = os.path.dirname(frames_folder)
    annotations_dir = os.path.join(data_set_dir, "Annotations")

    os.makedirs(annotations_dir, exist_ok=True)

    with open(os.path.join(annotations_dir, "face_presence_summary.json"), "w") as f:
        json.dump(summary_log, f, indent=4)

    with open(os.path.join(annotations_dir, "face_suspicious_events.json"), "w") as f:
        json.dump(suspicious_events, f, indent=4)

    print("✅ DNN Face detection completed")
    print(f"📁 Logs saved in: {annotations_dir}")
    print(f"⚠ Suspicious events: {len(suspicious_events)}")
    print(f"📂 Face-missing frames saved in: {missing_dir}")


if __name__ == "__main__":
    frames_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Data_Set\Extracted_frames"
    model_dir = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\models"
    output_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Outputs\reports"

    run_face_detection_dnn(
        frames_folder,
        model_dir,
        output_folder,
        fps=2,
        absence_threshold=3
    )
