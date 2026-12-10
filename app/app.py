import json
import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gradcam import generate_heatmap, softmax_1d
from train import extract_features

# Color Palette (Modern Dark Botanical Theme)
BG_MAIN = "#0F172A"      # Deep slate background
BG_CARD = "#1E293B"      # Card surface
BG_SUBCARD = "#0B1120"   # Inset preview surface
BORDER_COL = "#334155"   # Subtle border
ACCENT = "#10B981"       # Emerald accent
ACCENT_HOVER = "#059669"
BTN_SEC = "#334155"
BTN_SEC_HOVER = "#475569"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
STATUS_OK = "#10B981"
STATUS_WARN = "#F59E0B"
STATUS_ALERT = "#EF4444"


class FloraSenseApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("FloraSense — Offline Edge Plant Pathology")
        self.root.geometry("1040x680")
        self.root.minsize(960, 630)
        self.root.configure(bg=BG_MAIN)

        self.bundle_path = PROJECT_ROOT / "models" / "florasense_edge_bundle.npz"
        self.treatment_path = PROJECT_ROOT / "data" / "treatment.json"
        self.default_test_dir = PROJECT_ROOT / "data" / "split" / "test"

        self.W, self.b, self.mean, self.std, self.classes = self._load_bundle()
        self.treatments = self._load_treatments()
        self.all_test_images = self._collect_test_images()

        self._build_ui()

        if self.all_test_images:
            self.analyze_image(self.all_test_images[0])

    def _load_bundle(self):
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Edge bundle not found: {self.bundle_path}. Run src/export_light.py first."
            )
        data = np.load(self.bundle_path, allow_pickle=False)
        classes = json.loads(str(data["classes_json"]))
        return data["W"], data["b"], data["mean"], data["std"], classes

    def _load_treatments(self) -> dict:
        if self.treatment_path.exists():
            return json.loads(self.treatment_path.read_text(encoding="utf-8"))
        return {}

    def _collect_test_images(self) -> list[Path]:
        if not self.default_test_dir.exists():
            return []
        images: list[Path] = []
        for cls_dir in sorted(self.default_test_dir.iterdir()):
            if cls_dir.is_dir():
                for p in sorted(cls_dir.iterdir()):
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        images.append(p)
        return images

    def _style_button(self, btn: tk.Button, bg: str, hover_bg: str) -> None:
        btn.configure(
            bg=bg,
            fg=TEXT_PRIMARY,
            activebackground=hover_bg,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=8,
        )
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover_bg))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))

    def _build_ui(self) -> None:
        # 1. Header Bar
        header = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COL, highlightthickness=1)
        header.pack(fill=tk.X, padx=18, pady=(16, 10))

        title_wrap = tk.Frame(header, bg=BG_CARD)
        title_wrap.pack(side=tk.LEFT, padx=16, pady=12)

        tk.Label(
            title_wrap,
            text="FloraSense",
            bg=BG_CARD,
            fg=ACCENT,
            font=("Segoe UI", 16, "bold"),
        ).pack(side=tk.LEFT)

        tk.Label(
            title_wrap,
            text="  |  Offline Edge Plant Pathology & Explainable Vision",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, pady=(3, 0))

        btn_wrap = tk.Frame(header, bg=BG_CARD)
        btn_wrap.pack(side=tk.RIGHT, padx=16, pady=10)

        rand_btn = tk.Button(btn_wrap, text="Random Test Sample", command=self.pick_random_sample)
        self._style_button(rand_btn, BTN_SEC, BTN_SEC_HOVER)
        rand_btn.pack(side=tk.LEFT, padx=(0, 10))

        upload_btn = tk.Button(btn_wrap, text="Select Leaf Image", command=self.pick_image)
        self._style_button(upload_btn, ACCENT, ACCENT_HOVER)
        upload_btn.pack(side=tk.LEFT)

        # File Path Sub-bar
        path_bar = tk.Frame(self.root, bg=BG_MAIN)
        path_bar.pack(fill=tk.X, padx=20, pady=(0, 8))

        tk.Label(
            path_bar,
            text="ACTIVE FILE:",
            bg=BG_MAIN,
            fg=ACCENT,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        self.file_label = tk.Label(
            path_bar,
            text="None",
            bg=BG_MAIN,
            fg=TEXT_MUTED,
            font=("Consolas", 9),
        )
        self.file_label.pack(side=tk.LEFT, padx=(8, 0))

        # 2. Main Visual Panels (Original + Heatmap)
        cards_row = tk.Frame(self.root, bg=BG_MAIN)
        cards_row.pack(fill=tk.BOTH, expand=True, padx=18, pady=4)
        cards_row.columnconfigure(0, weight=1)
        cards_row.columnconfigure(1, weight=1)
        cards_row.rowconfigure(0, weight=1)

        self.orig_panel = self._create_image_card(
            cards_row, col=0, title="ORIGINAL LEAF INPUT", subtitle="Raw RGB specimen"
        )
        self.heat_panel = self._create_image_card(
            cards_row, col=1, title="EXPLAINABILITY SALIENCY MAP", subtitle="Discoloration & lesion focus"
        )

        # 3. Bottom Diagnostic & Advisory Card
        bottom_card = tk.Frame(
            self.root, bg=BG_CARD, highlightbackground=BORDER_COL, highlightthickness=1
        )
        bottom_card.pack(fill=tk.X, padx=18, pady=(10, 16))
        bottom_card.columnconfigure(0, weight=3)
        bottom_card.columnconfigure(1, weight=2)

        # Left Column: Diagnosis + Advisory
        diag_col = tk.Frame(bottom_card, bg=BG_CARD)
        diag_col.grid(row=0, column=0, sticky="nsew", padx=18, pady=14)

        badge_row = tk.Frame(diag_col, bg=BG_CARD)
        badge_row.pack(fill=tk.X)

        self.status_badge = tk.Label(
            badge_row,
            text="STATUS",
            bg=STATUS_OK,
            fg=BG_MAIN,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        self.status_badge.pack(side=tk.LEFT)

        self.class_label = tk.Label(
            badge_row,
            text="—",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 13, "bold"),
        )
        self.class_label.pack(side=tk.LEFT, padx=(12, 0))

        # Confidence bar
        conf_row = tk.Frame(diag_col, bg=BG_CARD)
        conf_row.pack(fill=tk.X, pady=(10, 8))

        self.conf_text = tk.Label(
            conf_row,
            text="Confidence: 0.0%",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        )
        self.conf_text.pack(side=tk.LEFT)

        self.conf_canvas = tk.Canvas(
            conf_row, width=220, height=10, bg=BG_SUBCARD, highlightthickness=0
        )
        self.conf_canvas.pack(side=tk.LEFT, padx=(12, 0))
        self.conf_fill = self.conf_canvas.create_rectangle(0, 0, 0, 10, fill=ACCENT, width=0)

        self.summary_label = tk.Label(
            diag_col,
            text="Observation: —",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 9),
            anchor="w",
            wraplength=540,
            justify=tk.LEFT,
        )
        self.summary_label.pack(fill=tk.X, pady=(2, 4))

        self.action_label = tk.Label(
            diag_col,
            text="Recommended Step: —",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
            wraplength=540,
            justify=tk.LEFT,
        )
        self.action_label.pack(fill=tk.X)

        # Right Column: Top-3 Class Probabilities
        prob_col = tk.Frame(
            bottom_card, bg=BG_SUBCARD, highlightbackground=BORDER_COL, highlightthickness=1
        )
        prob_col.grid(row=0, column=1, sticky="nsew", padx=(0, 18), pady=14)

        tk.Label(
            prob_col,
            text="TOP-3 MODEL PROBABILITIES",
            bg=BG_SUBCARD,
            fg=ACCENT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=14, pady=(10, 6))

        self.top3_rows: list[tuple[tk.Label, tk.Canvas, int]] = []
        for _ in range(3):
            row = tk.Frame(prob_col, bg=BG_SUBCARD)
            row.pack(fill=tk.X, padx=14, pady=4)

            lbl = tk.Label(
                row,
                text="—",
                bg=BG_SUBCARD,
                fg=TEXT_PRIMARY,
                font=("Consolas", 9),
                anchor="w",
            )
            lbl.pack(fill=tk.X)

            bar = tk.Canvas(row, height=6, bg=BG_CARD, highlightthickness=0)
            bar.pack(fill=tk.X, pady=(2, 0))
            fill_id = bar.create_rectangle(0, 0, 0, 6, fill=ACCENT, width=0)
            self.top3_rows.append((lbl, bar, fill_id))

    def _create_image_card(
        self, parent: tk.Frame, col: int, title: str, subtitle: str
    ) -> tk.Label:
        card = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER_COL, highlightthickness=1)
        card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 8 if col == 0 else 0))

        top = tk.Frame(card, bg=BG_CARD)
        top.pack(fill=tk.X, padx=14, pady=(10, 6))

        tk.Label(
            top, text=title, bg=BG_CARD, fg=TEXT_PRIMARY, font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT)

        tk.Label(
            top, text=subtitle, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8)
        ).pack(side=tk.RIGHT)

        holder = tk.Frame(card, bg=BG_SUBCARD)
        holder.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 14))

        img_lbl = tk.Label(holder, bg=BG_SUBCARD, fg=TEXT_MUTED, text="No image loaded")
        img_lbl.pack(expand=True)
        return img_lbl

    def _to_rounded_photo(
        self, bgr_img: np.ndarray, size: tuple[int, int] = (310, 310), radius: int = 14
    ) -> ImageTk.PhotoImage:
        resized = cv2.resize(bgr_img, size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).convert("RGBA")

        mask = Image.new("L", size, 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle((0, 0, size[0], size[1]), radius=radius, fill=255)
        pil_img.putalpha(mask)
        return ImageTk.PhotoImage(pil_img)

    def pick_image(self) -> None:
        path_str = filedialog.askopenfilename(
            title="Choose a leaf image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")],
        )
        if path_str:
            self.analyze_image(Path(path_str))

    def pick_random_sample(self) -> None:
        if not self.all_test_images:
            messagebox.showinfo("No Samples", "No images found in data/split/test.")
            return
        self.analyze_image(random.choice(self.all_test_images))

    def analyze_image(self, img_path: Path) -> None:
        try:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                raise ValueError(f"Could not load image: {img_path}")

            feats = extract_features(img_path).reshape(1, -1)
            norm_feats = (feats - self.mean) / self.std
            logits = (norm_feats @ self.W + self.b).flatten()
            probs = softmax_1d(logits)

            pred_idx = int(np.argmax(probs))
            pred_class = self.classes[pred_idx]
            conf = float(probs[pred_idx])

            overlay = generate_heatmap(img_bgr)

            self.orig_photo = self._to_rounded_photo(img_bgr)
            self.heat_photo = self._to_rounded_photo(overlay)
            self.orig_panel.configure(image=self.orig_photo, text="")
            self.heat_panel.configure(image=self.heat_photo, text="")

            info = self.treatments.get(pred_class, {})
            status_text = info.get("status", pred_class)
            summary = info.get("summary", "No observation available.")
            action = info.get("action", "Consult local agricultural guidance.")

            if "healthy" in pred_class.lower():
                badge_col = STATUS_OK
            elif "late_blight" in pred_class.lower():
                badge_col = STATUS_ALERT
            else:
                badge_col = STATUS_WARN

            clean_name = pred_class.replace("___", " — ").replace("_", " ")
            self.file_label.configure(text=str(img_path))
            self.status_badge.configure(text=status_text.upper(), bg=badge_col)
            self.class_label.configure(text=clean_name)

            self.conf_text.configure(text=f"Confidence: {conf:.2%}")
            self.conf_canvas.coords(self.conf_fill, 0, 0, int(220 * conf), 10)
            self.conf_canvas.itemconfigure(self.conf_fill, fill=badge_col)

            self.summary_label.configure(text=f"Observation: {summary}")
            self.action_label.configure(text=f"Recommended Step: {action}")

            # Update Top-3 probabilities
            top3_indices = np.argsort(probs)[::-1][:3]
            self.root.update_idletasks()
            for rank, idx in enumerate(top3_indices):
                lbl, bar, fill_id = self.top3_rows[rank]
                c_name = self.classes[int(idx)].replace("___", " - ")
                p_val = float(probs[int(idx)])
                lbl.configure(text=f"{c_name:<26} {p_val:6.2%}")
                bar_w = max(bar.winfo_width(), 260)
                bar.coords(fill_id, 0, 0, int(bar_w * p_val), 6)
                bar.itemconfigure(fill_id, fill=badge_col if rank == 0 else "#64748B")

        except Exception as exc:
            messagebox.showerror("Error", str(exc))


def main() -> None: 
    root = tk.Tk()
    FloraSenseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()