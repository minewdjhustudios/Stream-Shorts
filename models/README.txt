Optional model files (run:  python src\download_models.py)
  face_detection_yunet_2023mar.onnx   better face detector (angles, glasses, partial faces)
  face_landmarker.task                MediaPipe blendshapes for real expression scores
  *.rnnn                              optional RNNoise model for mic-only denoise (settings.AUDIO_DENOISE_RNNOISE_MODEL)
Nothing breaks if these are missing: the pipeline falls back (Haar detector, facecam-movement expression score, afftdn).
