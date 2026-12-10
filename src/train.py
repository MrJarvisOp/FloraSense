import json
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def extract_features(img_path: Path) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Image read nahi ho payi: {img_path}")

    img = cv2.resize(img, (128, 128))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

    hists = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
    hists /= max(float(hists.sum()), 1.0)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(grad_x**2 + grad_y**2)

    stats = np.array(
        [gray.mean(), gray.std(), edge_mag.mean(), edge_mag.std()],
        dtype=np.float32,
    )
    return np.concatenate([hists, stats])


def load_split(split_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    class_dirs = [d for d in sorted(split_dir.iterdir()) if d.is_dir()]
    classes = [d.name for d in class_dirs]

    X_list: list[np.ndarray] = []
    y_list: list[int] = [] 

    for label_idx, class_dir in enumerate(class_dirs):
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                X_list.append(extract_features(img_path))
                y_list.append(label_idx)

    return np.vstack(X_list), np.array(y_list, dtype=np.int64), classes


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def train_numpy_classifier(
    split_dir: Path = Path("data/split"),
    model_out: Path = Path("models/florasense_model.npz"),
    epochs: int = 300,
    lr: float = 0.05,
    reg: float = 1e-3,
) -> None:
    X_train, y_train, classes = load_split(split_dir / "train")
    X_val, y_val, _ = load_split(split_dir / "val")

    mean = X_train.mean(axis=0, keepdims=True)
    std = np.where(X_train.std(axis=0, keepdims=True) < 1e-6, 1.0, X_train.std(axis=0, keepdims=True))

    X_tr = (X_train - mean) / std
    X_va = (X_val - mean) / std

    n_samples, n_features = X_tr.shape
    n_classes = len(classes)

    rng = np.random.default_rng(42)
    W = rng.normal(0.0, 0.01, size=(n_features, n_classes)).astype(np.float32)
    b = np.zeros((1, n_classes), dtype=np.float32)

    y_onehot = np.eye(n_classes, dtype=np.float32)[y_train]

    for _ in range(epochs):
        probs = softmax(X_tr @ W + b)
        grad_logits = (probs - y_onehot) / n_samples
        grad_W = X_tr.T @ grad_logits + reg * W
        grad_b = np.sum(grad_logits, axis=0, keepdims=True)

        W -= lr * grad_W
        b -= lr * grad_b

    train_preds = np.argmax(X_tr @ W + b, axis=1)
    val_preds = np.argmax(X_va @ W + b, axis=1)

    train_acc = float(np.mean(train_preds == y_train))
    val_acc = float(np.mean(val_preds == y_val))

    model_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        model_out,
        W=W,
        b=b,
        mean=mean,
        std=std,
        classes_json=json.dumps(classes),
    )

    print(f"Classes: {classes}")
    print(f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
    print(f"Model saved at: {model_out}")


if __name__ == "__main__":
    train_numpy_classifier()