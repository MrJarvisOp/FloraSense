import random 
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def prepare_split(
    raw_dir: Path = Path("data/raw"),
    out_dir: Path = Path("data/split"),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Folder nahi mila: {raw_dir}")

    rng = random.Random(seed)
    class_dirs = [d for d in sorted(raw_dir.iterdir()) if d.is_dir()]

    if not class_dirs:
        raise ValueError(f"{raw_dir} ke andar koi class folder nahi mila.")

    for class_dir in class_dirs:
        images = [
            p for p in sorted(class_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not images:
            print(f"Khali folder chhoda gaya: {class_dir.name}")
            continue

        rng.shuffle(images)
        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits = {
            "train": images[:n_train],
            "val": images[n_train : n_train + n_val],
            "test": images[n_train + n_val :],
        }

        for split_name, split_files in splits.items():
            target_folder = out_dir / split_name / class_dir.name
            target_folder.mkdir(parents=True, exist_ok=True)
            for src_file in split_files:
                shutil.copy2(src_file, target_folder / src_file.name)

        print(
            f"{class_dir.name}: total={n_total} | "
            f"train={len(splits['train'])} | val={len(splits['val'])} | test={len(splits['test'])}"
        )


if __name__ == "__main__":
    prepare_split()