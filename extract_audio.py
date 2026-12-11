# extract_images.py
import cv2
import os

def extract_frames(video_file="video.mp4", output_folder="frames", frame_interval=60):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    cap = cv2.VideoCapture(video_file)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            cv2.imwrite(os.path.join(output_folder, f"frame_{saved_count}.jpg"), frame)
            saved_count += 1
        frame_count += 1
    cap.release()
    print(f"✅ Saved {saved_count} frames to {output_folder}")

if __name__ == "__main__":
    video_file = "video.mp4"  # optional, only if you also want video frames
    extract_frames(video_file)
