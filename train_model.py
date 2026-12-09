"""
Create the deployment model file used by app.py.

- Read grayscale images with OpenCV
- Resize to 28 x 28
- Flatten to 784 features
- Use the image-folder name as the label
- 80/20 stratified train/test split
- KNeighborsClassifier (default k=5, or tuned with --tune)
- Print accuracy, per-class precision/recall/F1 and a confusion matrix
- Save the trained KNN model with joblib

Note: the training digits are WHITE on a BLACK background. preprocessing.py
converts uploaded photos to that same format at inference time.

Usage:
    python train_model.py          # same model as before (k=5)
    python train_model.py --tune   # 5-fold search over k / weights / metric

Expected project structure:

project/
├── MNIST.zip
├── train_model.py
├── preprocessing.py
├── app.py
├── requirements.txt
└── mnist_knn_model.pkl   <-- created by this script
"""

import argparse

import os
import zipfile
from pathlib import Path

import cv2
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier


ZIP_PATH = Path("MNIST.zip")
EXTRACT_DIR = Path("MNIST")
MODEL_PATH = Path("mnist_knn_model.pkl")


def find_digit_folder(root: Path) -> Path:
    """Find a folder containing digit-named subfolders 0...9."""
    candidates = [root]

    for path in root.rglob("*"):
        if path.is_dir():
            candidates.append(path)

    for path in candidates:
        subfolders = {p.name for p in path.iterdir() if p.is_dir()}
        if set(str(i) for i in range(10)).issubset(subfolders):
            return path

    raise FileNotFoundError(
        "Could not find a folder containing digit folders 0,1,2,...,9."
    )


def load_images(data_dir: Path):
    rows = []
    labels = []

    # Keep the same basic preprocessing as the notebook.
    for digit in sorted(
        [p for p in data_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name
    ):
        label = digit.name

        if label not in {str(i) for i in range(10)}:
            continue

        for image_path in sorted(digit.iterdir()):
            if not image_path.is_file():
                continue

            ndarray = cv2.imread(str(image_path), 0)

            if ndarray is None:
                continue

            resized = cv2.resize(ndarray, (28, 28))
            flattened = resized.flatten()

            rows.append(flattened)
            labels.append(label)

    if not rows:
        raise ValueError("No valid digit images were found.")

    return np.asarray(rows, dtype=np.uint8), np.asarray(labels)


def main(tune: bool = False):
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            "MNIST.zip was not found. Put your MNIST.zip file in the "
            "same folder as train_model.py."
        )

    if not EXTRACT_DIR.exists():
        print("Extracting MNIST.zip...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_file:
            zip_file.extractall(EXTRACT_DIR)

    data_dir = find_digit_folder(EXTRACT_DIR)
    print(f"Using image directory: {data_dir}")

    X, y = load_images(data_dir)

    print(f"Dataset shape: {X.shape}")
    print(f"Classes: {sorted(set(y))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=0.8,
        random_state=42,
        stratify=y,
    )

    if tune:
        # Cross-validate on the training split only; the test split stays unseen.
        search = GridSearchCV(
            KNeighborsClassifier(),
            {
                "n_neighbors": [1, 3, 5, 7, 9],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"],
            },
            cv=5,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        print(f"Best params: {search.best_params_}")
        print(f"Best CV accuracy: {search.best_score_:.4f}")
        knn = search.best_estimator_
    else:
        knn = KNeighborsClassifier()
        knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Test accuracy: {accuracy:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, digits=3))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix(y_test, y_pred))

    # Save the model and useful metadata.
    artifacts = {
        "model": knn,
        "image_size": (28, 28),
        "n_features": 784,
        "classes": sorted(set(y)),
        "test_accuracy": float(accuracy),
        "preprocessing": [
            "grayscale",
            "resize_to_28x28",
            "flatten",
        ],
    }

    joblib.dump(artifacts, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tune",
        action="store_true",
        help="grid-search k, weights and distance metric",
    )
    main(tune=parser.parse_args().tune)
