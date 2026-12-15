from pathlib import Path

import numpy as np

from preprocess import build_dataset
from train import train
from evaluate import evaluate_test

CLASSES = ["cat", "dog"]
DATASET_FILE = Path("train.npz")
DATA_DIR = Path("train") # path to training data
SIZE = 96 # crop to 96x96
TEST_FILE = Path("test.npz")
TEST_DIR = Path("test")  # path to test data
OUTPUT_DIR = Path("output") #outputs resized images here, these are not used


def main():
    if DATASET_FILE.exists():
        load_and_train()
        evaluate_test()
    else:
        preprocess()


def load_and_train():
    #Load data: images (N, 96, 96, 1) uint8, labels 0 = mc, 1 = ds
    data = np.load(DATASET_FILE)
    images, labels = data["images"], data["labels"].astype(np.float32)
    train(images, labels)


def preprocess():
    #Build training set
    images, labels, paths = build_dataset(DATA_DIR, CLASSES, SIZE, output_dir=OUTPUT_DIR / "train")
    np.savez(DATASET_FILE, images=images, labels=labels, paths=paths)

    #Build test set
    test_images, test_labels, test_paths = build_dataset(TEST_DIR, CLASSES, SIZE, output_dir=OUTPUT_DIR / "test")
    np.savez(TEST_FILE, images=test_images, labels=test_labels, paths=test_paths)

    print(f"Preprocessing done, saved in {DATASET_FILE}, test saved in {TEST_FILE}")


if __name__ == "__main__":
    main()
