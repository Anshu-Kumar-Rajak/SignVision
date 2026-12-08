# Traffic Sign Recognition (GTSRB) — VS Code

CNN-based German Traffic Sign Recognition project adapted from the Colab notebook.

## 1. Open in VS Code
Extract/open this folder in VS Code. Use **File → Open Folder** and select `TrafficSignRecognition_VSCode`.

## 2. Create a virtual environment (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run this once in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Run each step
Run from the project root (the folder containing `README.md`):

```powershell
python -m src.preprocess
python -m src.eda
python -m src.train
python -m src.evaluate
python -m src.predict --image "path\to\your\traffic_sign.jpg"
```

The preprocessing step downloads the public GTSRB dataset through KaggleHub. Internet access is required for the first download. Dataset files are stored under `data/`; the trained model and plots/reports are saved under `models/` and `outputs/`.

## Model and preprocessing
- 43 classes; image size 30×30 RGB
- OpenCV reads BGR, converts to RGB, resizes with `INTER_NEAREST`, scales pixels to 0–1
- Stratified 80/20 train-test split; training labels are one-hot encoded
- CNN: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool → Flatten → Dense(128) → Dropout(0.4) → Softmax(43)
- Adam optimizer, categorical cross-entropy, early stopping and best-validation-accuracy checkpoint

Note: 30×30 images can look pixelated when enlarged; that is expected from the notebook's preprocessing size. Keep prediction preprocessing identical to training.

## VS Code tips
Select the `.venv` interpreter: `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.
Use the Python extension. If TensorFlow cannot use your GPU on Windows, training can still run on CPU but will be slower.
