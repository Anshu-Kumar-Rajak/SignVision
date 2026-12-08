# Sign Vision Frontend Setup

This project includes a Flask web frontend connected to the existing trained CNN prediction pipeline.

## 1. Put your trained model in place

Copy `traffic_sign_cnn.keras` into:

```text
models/traffic_sign_cnn.keras
```

The original GTSRB dataset is not needed for image prediction.

## 2. Install dependencies

Open a terminal in the project root and run:

```powershell
pip install -r requirements.txt
```

## 3. Start the frontend

```powershell
python app.py
```

Open the local address printed in the terminal (usually `http://127.0.0.1:5000`). Upload a JPG, JPEG, PNG, or WEBP traffic sign image and click **Recognize sign**.

The app uses the same 30x30 RGB resize and `/255.0` normalization as the project's prediction code. It shows the predicted class, confidence, and top three classes. Uploaded images are saved under `static/uploads/`.
