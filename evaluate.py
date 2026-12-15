from pathlib import Path

import numpy as np

MODEL_FILE = Path("logreg_model.npz") # saved by train.py
TEST_FILE = Path("test.npz")


def evaluate_test():
    """Test the trained model from logreg_model.npz against the test set in test.npz."""
    if not MODEL_FILE.exists():
        print(f"No model found at {MODEL_FILE}, run training first")
        return

    # Load model: weights + normalization stats saved by train.py
    model = np.load(MODEL_FILE)
    w, b = model["w"], model["b"]
    mean, std = float(model["mean"]), float(model["std"])

    # Load test set and apply the SAME normalization as during training
    test_set = np.load(TEST_FILE)
    x = test_set["images"].astype(np.float32) / 255.0
    y = test_set["labels"].astype(np.float32)
    x = ((x - mean) / std).reshape(len(x), -1)

    # Predict: p = probability of class 1 (ds), same as predict() in train.py
    p = 1 / (1 + np.exp(-np.clip(x @ w + b, -30, 30)))
    pred = (p > 0.5).astype(np.float32)

    accuracy = (pred == y).mean()
    recall_mc = (pred[y == 0] == 0).mean()   # per-class recall
    recall_ds = (pred[y == 1] == 1).mean()
    balanced = (recall_mc + recall_ds) / 2
    n_correct = (pred == y).sum()

    print(f"test {len(y)} (mc {(y == 0).sum():.0f}, ds {(y == 1).sum():.0f})")
    print(f"test acc {accuracy:.2f} ({n_correct}/{len(y)})  "
          f"bal {balanced:.2f}  recall mc {recall_mc:.2f}, ds {recall_ds:.2f}")