import json
from pathlib import Path

import numpy as np


def export_lightweight_bundle(
    model_path: Path = Path("models/florasense_model.npz"),
    bundle_out: Path = Path("models/florasense_edge_bundle.npz"),
    meta_out: Path = Path("models/model_meta.json"),
) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file nahi mili: {model_path}")

    data = np.load(model_path, allow_pickle=False)
    W = data["W"].astype(np.float32)
    b = data["b"].astype(np.float32)
    mean = data["mean"].astype(np.float32)
    std = data["std"].astype(np.float32)
    classes = json.loads(str(data["classes_json"]))

    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        bundle_out,
        W=W,
        b=b,
        mean=mean,
        std=std,
        classes_json=json.dumps(classes),
    )

    meta = {
        "project": "FloraSense",
        "mode": "offline-lightweight-edge",
        "num_classes": len(classes),
        "classes": classes,
        "feature_dim": int(W.shape[0]),
        "bundle_file": str(bundle_out),
    }
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    orig_kb = model_path.stat().st_size / 1024.0
    comp_kb = bundle_out.stat().st_size / 1024.0
    print(f"Exported Bundle : {bundle_out} ({comp_kb:.1f} KB vs {orig_kb:.1f} KB)")
    print(f"Saved Metadata  : {meta_out}")


if __name__ == "__main__":
    export_lightweight_bundle() 