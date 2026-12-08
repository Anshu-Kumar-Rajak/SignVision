import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import tensorflow as tf

from src.config import DATA_DIR, MODEL_DIR, OUTPUT_DIR, BATCH_SIZE, NUM_CLASSES

def main():
    model_path = MODEL_DIR / "traffic_sign_cnn.keras"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run `python -m src.train` first.")

    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    model = tf.keras.models.load_model(model_path)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    probabilities = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = np.argmax(y_test, axis=1)
    report = classification_report(
        y_true, y_pred, labels=np.arange(NUM_CLASSES), zero_division=0
    )
    print(report)
    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(15, 15))
    ConfusionMatrixDisplay(confusion_matrix=cm).plot(
        ax=ax, xticks_rotation="vertical", colorbar=False
    )
    plt.title("Traffic Sign Recognition Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
