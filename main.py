from pathlib import Path

import numpy as np

from preprocess import build_dataset

CLASSES = ["mc", "ds"]   # cat types
DATASET_FILE = Path("train.npz")
DATA_DIR = Path("train") # path to training data
SIZE = 96 # crop to 96x96
TEST_FILE = Path("test.npz")
TEST_DIR = Path("test")  # path to test data
OUTPUT_DIR = Path("output") #outputs resized images here, these are not used


def main():
    if DATASET_FILE.exists():
        #Load training file
        data = np.load(DATASET_FILE)
        images, labels = data["images"], data["labels"]
        print(f"Dataset loaded from {DATASET_FILE}")

        #Load test set
        test_set = np.load(TEST_FILE)
        test_images, test_labels = test_set["images"], test_set["labels"]
        print(f"Test set loaded from {TEST_FILE}")
    else:
        #Build training set
        images, labels, paths = build_dataset(DATA_DIR, CLASSES, SIZE, output_dir=OUTPUT_DIR / "train")
        np.savez(DATASET_FILE, images=images, labels=labels, paths=paths)

        #Build test set
        test_images, test_labels, test_paths = build_dataset(TEST_DIR, CLASSES, SIZE, output_dir=OUTPUT_DIR / "test")
        np.savez(TEST_FILE, images=test_images, labels=test_labels, paths=test_paths)

        print(f"Preprocessing done, saved in {DATASET_FILE}, test saved in {TEST_FILE}")

    print(images.shape, images.dtype, np.bincount(labels))


if __name__ == "__main__":
    main()
