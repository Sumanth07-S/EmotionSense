from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

BASE = Path(__file__).parent
V2 = BASE / "models" / "emotion_cnn_v2.keras"  # your own Colab model, used if present

if V2.is_file():  # needs: pip install tensorflow
    from tensorflow import keras
    net = keras.models.load_model(V2, compile=False)
    LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
    SIZE, NAME = 48, "Your CNN V2"
    run = lambda b: net(b, training=False).numpy()  # model rescales internally
else:
    import onnxruntime as ort
    net = ort.InferenceSession(str(BASE / "models" / "fer.onnx"), providers=["CPUExecutionProvider"])
    LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
    SIZE, NAME = 64, "mini-XCEPTION (FER-2013)"
    run = lambda b: net.run(None, {net.get_inputs()[0].name: (b / 255 - 0.5) * 2})[0]

cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
app = FastAPI(title="EmotionSense")

@app.get("/")
def page():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/api/health")
def health():
    return {"model": NAME}

@app.post("/api/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image must be 8 MB or smaller.")
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if gray is None:
        raise HTTPException(400, "Could not read that image. Use JPG, PNG or WEBP.")
    faces = []
    for x, y, w, h in cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48)):
        crop = cv2.resize(gray[y:y + h, x:x + w], (SIZE, SIZE)).astype("float32")
        probs = run(crop.reshape(1, SIZE, SIZE, 1))[0]
        faces.append({"box": [int(x), int(y), int(w), int(h)],
                      "probs": {n: float(p) for n, p in zip(LABELS, probs)}})
    faces.sort(key=lambda f: -f["box"][2] * f["box"][3])
    return {"faces": faces}
