import json
from pathlib import Path

import cv2
import numpy as np

from train import extract_features


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def generate_heatmap(img_bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(img_bgr, (224, 224))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32)

    # Leaf hue (~25-95 in OpenCV 0-180 scale) se hatkar discoloration/spots highlight karna
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    non_green_mask = np.clip(np.abs(hue - 55.0) / 45.0, 0.0, 1.0)
    spot_score = (0.65 * non_green_mask + 0.35 * sat) * (0.4 + 0.6 * (1.0 - val * 0.5))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.sqrt(gx**2 + gy**2)
    edges = edges / max(float(edges.max()), 1.0)

    combined = 0.75 * spot_score + 0.25 * edges
    combined = cv2.GaussianBlur(combined, (21, 21), 0)
    combined = combined - combined.min()
    if combined.max() > 1e-6:
        combined = combined / combined.max()

    heatmap_u8 = np.uint8(255 * combined)
    colored_map = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(resized, 0.60, colored_map, 0.40, 0)
    return overlay


def find_sample_image(test_dir: Path) -> Path:
    for cls_dir in sorted(test_dir.iterdir()):
        if cls_dir.is_dir():
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    return p
    raise FileNotFoundError(f"Test image nahi mili: {test_dir}")


def run_explain(
    model_path: Path = Path("models/florasense_model.npz"),
    test_dir: Path = Path("data/split/test"),
    out_path: Path = Path("models/heatmap_preview.png"),
) -> None:
    bundle = np.load(model_path, allow_pickle=False)
    W = bundle["W"]
    b = bundle["b"]
    mean = bundle["mean"]
    std = bundle["std"]
    classes = json.loads(str(bundle["classes_json"]))

    sample_path = find_sample_image(test_dir)
    feats = extract_features(sample_path).reshape(1, -1)
    norm_feats = (feats - mean) / std
    logits = (norm_feats @ W + b).flatten()
    probs = softmax_1d(logits)

    pred_idx = int(np.argmax(probs))
    pred_class = classes[pred_idx]
    confidence = float(probs[pred_idx])

    img_bgr = cv2.imread(str(sample_path))
    overlay = generate_heatmap(img_bgr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)

    print(f"Sample Image : {sample_path}")
    print(f"Predicted    : {pred_class} (confidence: {confidence:.4f})")
    print(f"Heatmap Saved: {out_path}")


if __name__ == "__main__":
    run_explain() 