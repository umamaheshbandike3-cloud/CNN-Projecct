import cv2
import os

def extract_frames(video_path, output_folder, desired_fps=2):

    if not os.path.exists(video_path):
        print("❌ Video file not found.")
        return

    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Could not open video.")
        return

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(original_fps / desired_fps)

    print(f"🎥 Original FPS: {original_fps}")
    print(f"📸 Extracting 1 frame every {frame_interval} frames")

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % frame_interval == 0:
            frame_filename = os.path.join(
                output_folder,
                f"frame_{saved_count:05d}.jpg"
            )
            cv2.imwrite(frame_filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"✅ Done! {saved_count} frames saved.")


if __name__ == "__main__":

    video_path = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Data_Set\Raw_Video\Exam Video.mp4"

    output_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Data_Set\Extracted_frames"

    extract_frames(video_path, output_folder, desired_fps=2)
