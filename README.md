# EmotionSense
Windows: double-click `run.bat`. Others: `pip install -r requirements.txt` then `python -m uvicorn main:app`. Open http://127.0.0.1:8000 (use this address, or the camera is blocked).

Model: fer2013_mini_XCEPTION (66% reported accuracy, FER-2013) from github.com/oarriaga/face_classification, converted to ONNX. License in models/.

Own model: train with the notebook in Google Colab, put `emotion_cnn_v2.keras` in `models/`, `pip install tensorflow`, restart.
