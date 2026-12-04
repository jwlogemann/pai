from pathlib import Path

import numpy as np

from preprocess import build_dataset

DATASET_FILE = Path("cats_96.npz")


def main():
    if DATASET_FILE.exists():
        data = np.load(DATASET_FILE)
        images, labels = data["images"], data["labels"]
        print(f"Dataset geladen uit {DATASET_FILE}")
    else:
        images, labels, paths = build_dataset()
        np.savez(DATASET_FILE, images=images, labels=labels, paths=paths)
        print(f"Preprocessing klaar, opgeslagen in {DATASET_FILE}")

    print(images.shape, images.dtype, np.bincount(labels))


if __name__ == "__main__":
    main()

