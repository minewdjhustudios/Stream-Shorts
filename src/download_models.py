"""
One-time download of the optional model files into models\  [overhaul 14.1, 13.9].

    python src\download_models.py

  face_detection_yunet_2023mar.onnx   OpenCV's YuNet face detector (about 0.2 MB) - handles angles, glasses, partial faces
  face_landmarker.task                MediaPipe Face Landmarker with blendshapes (about 3.7 MB) - real expression scores
URLs are the official OpenCV Zoo and MediaPipe model hosts; if a URL has moved the script says so and you can place the file by hand.
"""
import os
import sys
import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

MODELS = [
    (settings.YUNET_MODEL_FILE,
     "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    (settings.FACE_LANDMARKER_FILE,
     "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
]


def main():
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    for path, url in MODELS:
        if os.path.exists(path) and os.path.getsize(path) > 10000:
            print(f"OK (already there): {os.path.basename(path)}")
            continue
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            print(f"Downloaded {os.path.basename(path)} ({len(r.content) // 1024} KB)")
        except Exception as e:
            print(f"COULD NOT DOWNLOAD {os.path.basename(path)} ({e}).\n   Get it from {url} and save it to {path}")


if __name__ == "__main__":
    main()
