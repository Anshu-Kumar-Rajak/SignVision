import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from src.config import DATA_DIR, MODEL_DIR, OUTPUT_DIR, BATCH_SIZE, EPOCHS
from src.model import build_model

def main():
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    print("TensorFlow:", tf.__version__)
    print("Available GPUs:", tf.config.list_physical_devices("GPU"))
    model = build_model()
    model.summary()

    best_path = MODEL_DIR / "traffic_sign_cnn.keras"
    final_path = MODEL_DIR / "traffic_sign_cnn_final.keras"

    callbacks = [
        ModelCheckpoint(
            filepath=str(best_path), monitor="val_accuracy",
            save_best_only=True, mode="max", verbose=1
        ),
        EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=callbacks,
        shuffle=True,
    )
    model.save(final_path)
    print("Best checkpoint:", best_path)
    print("Final model:", final_path)

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("CNN Model Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy.png", dpi=150)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("CNN Model Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
