import json
from pathlib import Path

import numpy as np

from train import load_split


def evaluate_model(
    split_dir: Path = Path("data/split"),
    model_path: Path = Path("models/florasense_model.npz"),
) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model nahi mila: {model_path}")

    bundle = np.load(model_path, allow_pickle=False)
    W = bundle["W"]
    b = bundle["b"]
    mean = bundle["mean"]
    std = bundle["std"]
    classes = json.loads(str(bundle["classes_json"]))

    X_test, y_test, test_classes = load_split(split_dir / "test")
    if test_classes != classes:
        raise ValueError(f"Class order mismatch: {test_classes} vs {classes}")

    X_te = (X_test - mean) / std
    preds = np.argmax(X_te @ W + b, axis=1)

    overall_acc = float(np.mean(preds == y_test))
    print(f"Test Accuracy: {overall_acc:.4f}\n")

    print("Per-Class Accuracy:")
    for idx, cls_name in enumerate(classes):
        mask = y_test == idx
        total = int(np.sum(mask))
        correct = int(np.sum(preds[mask] == y_test[mask]))
        cls_acc = (correct / total) if total > 0 else 0.0
        print(f"  - {cls_name}: {cls_acc:.4f} ({correct}/{total})")


if __name__ == "__main__":
    evaluate_model() 