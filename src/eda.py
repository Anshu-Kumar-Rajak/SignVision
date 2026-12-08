import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import DATA_DIR, OUTPUT_DIR, NUM_CLASSES

def main():
    y_train = np.load(DATA_DIR / "y_train_int.npy")
    X_train = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
    counts = np.bincount(y_train, minlength=NUM_CLASSES)

    plt.figure(figsize=(14, 5))
    sns.barplot(x=np.arange(NUM_CLASSES), y=counts)
    plt.title("Training Images per Traffic Sign Class")
    plt.xlabel("Class ID")
    plt.ylabel("Number of Images")
    plt.xticks(np.arange(NUM_CLASSES))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.show()

    # Show up to 15 training examples.
    count = min(15, len(X_train))
    plt.figure(figsize=(12, 8))
    for i in range(count):
        plt.subplot(3, 5, i + 1)
        plt.imshow(X_train[i])
        plt.title(f"Class: {int(y_train[i])}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sample_images.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
