# EmotionSense

AI-powered facial emotion detection using CNN and a web-based interface.

## Features
- Real-time facial emotion detection.
- Webcam-based face detection.
- CNN-based emotion classification.
- Motivational messages based on detected emotions.
- Web interface for displaying predictions.

## Technologies Used
- Python
- FastAPI
- OpenCV
- ONNX Runtime
- HTML, CSS, JavaScript
- Convolutional Neural Network (CNN)

## Installation and Setup

### Windows
Double-click `run.bat`.

### Manual Setup
```bash
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open your browser:

`http://127.0.0.1:8000`

## Machine Learning Model

The project uses the FER2013 Mini XCEPTION model, converted to ONNX format.

- Model: `models/fer.onnx`
- Model license: `models/LICENSE_model.txt`
- Reported accuracy: 66% on FER-2013.

## Custom CNN Training

The repository includes the CNN training notebook:

`EmotionSense_CNN_V2_Training.ipynb`

You can train your own model using Google Colab.

## Project Structure

```text
EmotionSense/
├── models/
│   ├── fer.onnx
│   └── LICENSE_model.txt
├── static/
│   └── index.html
├── main.py
├── requirements.txt
├── run.bat
├── README.md
└── EmotionSense_CNN_V2_Training.ipynb
```

## Author
SUMANTH S

## Disclaimer
Facial emotion predictions are experimental estimates and may not accurately represent a person's actual emotional state.