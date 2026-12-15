import numpy as np
from pathlib import Path

MODEL_FILE = Path("logreg_model.npz") # saved by train.py

DATA_FILE = "train.npz"   # made by preprocess.py / main.py (training set only)
EPOCHS = 300
LR = 0.001
L2 = 0.01                   # weight decay strength
VALIDATION_FRACTION = 0.2          # part of the training set held out for validation
SEED = 0


def train(images, labels):
    # 2. Stratified train/validation split (same class ratio in both parts)
    # Split both training sets into 80/20 train / validation
    rng = np.random.default_rng(SEED)
    training_set, validation_set = [], []
    for label in np.unique(labels):
        idx = rng.permutation(np.where(labels == label)[0]) #shuffle trainings sets
        number_validation = round(len(idx) * VALIDATION_FRACTION)
        validation_set.extend(idx[:number_validation])
        training_set.extend(idx[number_validation:])
    training_set, validation_set = np.array(training_set), np.array(validation_set)

    # 3. Normalize with mean/std of the training part only, then flatten to (N, 9216)
    features = images.astype(np.float32) / 255.0 # convert int values to float, and divide by 255 so they're between 0 and 1
    mean, std = features[training_set].mean(), features[training_set].std() # get mean and standard deviation of the input trainigs set
    features = ((features - mean) / std).reshape(len(features), -1)
    #select trainings and validation data
    X_train, y_train = features[training_set], labels[training_set]
    X_val, y_val = features[validation_set], labels[validation_set]

    # 4. Class weights to compensate for the mc/ds imbalance: N / (2 * N_class)
    N = len(y_train)
    weight_ds = N / (2 * (y_train == 1).sum())
    weight_mc = N / (2 * (y_train == 0).sum())
    sample_w = np.where(y_train == 1, weight_ds, weight_mc)

    # 5. Model: z = X·w + b, p = sigmoid(z) = probability of class 1 (ds)
    w = np.zeros(X_train.shape[1], dtype=np.float32)
    b = 0.0

    def predict(X):
        return 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))


    def evaluate(X, y):
        pred = predict(X) > 0.5
        accuracy = (pred == y).mean()
        balanced = np.mean([(pred[y == c] == c).mean() for c in (0, 1)])  # mean recall per class
        return accuracy, balanced

    print(f"train {len(y_train)} (mc {(y_train == 0).sum()}, ds {(y_train == 1).sum()}), "
          f"val {len(y_val)} (mc {(y_val == 0).sum()}, ds {(y_val == 1).sum()})")
    print(f"baseline (always mc) val accuracy: {(y_val == 0).mean():.2f}")

    # 6. Gradient descent on the whole training set per step
    for epoch in range(EPOCHS + 1):
        p = predict(X_train)
        dz = sample_w * (p - y_train)                      # gradient of weighted BCE w.r.t. z
        w -= LR * (X_train.T @ dz / N + L2 * w)            # + L2 * w = weight decay
        b -= LR * dz.mean()

        if epoch % 20 == 0:
            loss = -np.mean(sample_w * (y_train * np.log(p + 1e-8) + (1 - y_train) * np.log(1 - p + 1e-8)))
            tr_acc, tr_bal = evaluate(X_train, y_train)
            va_acc, va_bal = evaluate(X_val, y_val)
            print(f"epoch {epoch:3d}  loss {loss:.3f}  "
                  f"train acc {tr_acc:.2f} bal {tr_bal:.2f}  val acc {va_acc:.2f} bal {va_bal:.2f}")

    # 7. Save the model (weights + normalization stats) for later evaluation on the test set
    np.savez(MODEL_FILE, w=w, b=b, mean=mean, std=std)
    print("Training completed")