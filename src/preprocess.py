from pathlib import Path
import numpy as np
import cv2
import kagglehub
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from src.config import DATA_DIR, IMG_SIZE, NUM_CLASSES, RANDOM_STATE

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}

def locate_train_folder(dataset_path: Path) -> Path:
    matches = list(dataset_path.rglob("Train"))
    if not matches:
        raise FileNotFoundError("Could not find a Train folder in the downloaded dataset.")
    return matches[0]

def main():
    print("Downloading/locating GTSRB dataset with KaggleHub...")
    dataset_path = Path(kagglehub.dataset_download(
        "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
    ))
    train_dir = locate_train_folder(dataset_path)
    print("Dataset:", dataset_path)
    print("Train folder:", train_dir)

    images, labels = [], []
    for class_id in range(NUM_CLASSES):
        class_dir = train_dir / str(class_id)
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        image_paths = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image, (IMG_SIZE, IMG_SIZE),
                interpolation=cv2.INTER_NEAREST
            )
            image = image.astype(np.float32) / 255.0
            images.append(image)
            labels.append(class_id)

    X = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if len(X) == 0:
        raise RuntimeError("No images were loaded. Check the dataset folder.")

    print("Images:", X.shape, "Labels:", y.shape)
    X_train, X_test, y_train_int, y_test_int = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    y_train = to_categorical(y_train_int, NUM_CLASSES)
    y_test = to_categorical(y_test_int, NUM_CLASSES)

    np.save(DATA_DIR / "X_train.npy", X_train)
    np.save(DATA_DIR / "y_train.npy", y_train)
    np.save(DATA_DIR / "X_test.npy", X_test)
    np.save(DATA_DIR / "y_test.npy", y_test)
    np.save(DATA_DIR / "y_train_int.npy", y_train_int)
    np.save(DATA_DIR / "y_test_int.npy", y_test_int)
    print("Preprocessed arrays saved in:", DATA_DIR)

if __name__ == "__main__":
    main()
