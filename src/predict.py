import argparse
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from src.config import IMG_SIZE, MODEL_DIR, CLASS_NAMES

def preprocess_image(image_path):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        image_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST
    )
    normalized = resized.astype(np.float32) / 255.0
    return image_rgb, np.expand_dims(normalized, axis=0)

def main():
    parser = argparse.ArgumentParser(description="Predict a GTSRB traffic sign from an image.")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument(
        "--model", default=str(MODEL_DIR / "traffic_sign_cnn.keras"),
        help="Path to trained .keras model"
    )
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    original, batch = preprocess_image(args.image)
    probabilities = model.predict(batch, verbose=0)[0]
    class_id = int(np.argmax(probabilities))
    confidence = float(probabilities[class_id]) * 100

    print("Predicted class ID:", class_id)
    print("Predicted sign:", CLASS_NAMES[class_id])
    print(f"Confidence: {confidence:.2f}%")

    plt.figure(figsize=(6, 6))
    plt.imshow(original)
    plt.title(f"{CLASS_NAMES[class_id]}\nConfidence: {confidence:.2f}%")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
