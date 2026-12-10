# FloraSense — Offline Edge Plant Pathology & Explainable Vision

**FloraSense** is a lightweight, offline-first plant disease classification and visual explainability project designed for low-resource and edge environments. Built with **Python**, **OpenCV**, and **NumPy**, it avoids heavy deep learning runtimes and GPU dependencies while still providing real-time leaf inspection, saliency heatmaps, and English crop-care advisories.

## UI Preview

![FloraSense Desktop UI](assets/ui_preview.png)

## How It Works (Architecture & Pipeline)

1. **Dataset Preparation (`src/prepare_data.py`)**
   - Organizes leaf images from selected plant pathology classes into structured **train**, **validation**, and **test** splits (`70% / 15% / 15%`).

2. **Lightweight Feature Extraction & Classifier (`src/train.py`)**
   - Resizes leaf images and extracts **HSV color histograms** (Hue, Saturation, Value) along with **Sobel gradient edge/texture statistics** using OpenCV and NumPy.
   - Standardizes features and trains a **softmax linear classifier** with L2 regularization, saving weights and normalization parameters to `models/florasense_model.npz`.

3. **Model Evaluation (`src/evaluate.py`)**
   - Evaluates the trained model on unseen test images (`data/split/test`) and prints both **overall test accuracy** and **per-class accuracy** so class-wise strengths and weak spots are easy to inspect.

4. **Visual Explainability / Saliency Heatmap (`src/gradcam.py`)**
   - Highlights leaf regions showing color deviation/discoloration and strong structural edges, blending a color-mapped saliency overlay (`COLORMAP_JET`) onto the leaf image and saving a preview at `models/heatmap_preview.png`.

5. **Edge Bundle Export (`src/export_light.py`)**
   - Exports a compressed edge model bundle (`models/florasense_edge_bundle.npz`) and metadata summary (`models/model_meta.json`) for fast offline inference.

6. **Advisory Database & Desktop UI (`data/treatment.json` & `app/app.py`)**
   - Maps predicted classes to concise English observations and practical next-step recommendations in `data/treatment.json`.
   - Provides a dark-themed Tkinter desktop interface (`app/app.py`) with **Select Leaf Image**, **Random Test Sample**, side-by-side original + saliency heatmap views, confidence meter, and **Top-3** class probabilities.

## Project Structure

```text
FloraSense/
├── app/
│   └── app.py                        # Desktop GUI for leaf inference & heatmap inspection
├── data/
│   ├── raw/                          # Local raw class folders (ignored in Git)
│   ├── split/                        # Local train/val/test split (ignored in Git)
│   └── treatment.json                # English disease observations & care guidance
├── models/
│   ├── florasense_model.npz          # Trained classifier weights & feature stats
│   ├── florasense_edge_bundle.npz    # Compressed edge inference bundle
│   ├── model_meta.json               # Model metadata & class labels
│   └── heatmap_preview.png           # Sample saliency heatmap output
├── src/
│   ├── prepare_data.py               # Train/val/test dataset splitter
│   ├── train.py                      # Feature extractor & softmax trainer
│   ├── evaluate.py                   # Test & per-class accuracy evaluator
│   ├── gradcam.py                    # Saliency heatmap generator
│   └── export_light.py               # Edge bundle & metadata exporter
├── .gitignore
├── README.md
└── requirements.txt
```

## Supported Classes

```text
- Potato___Early_blight
- Potato___healthy
- Potato___Late_blight
- Tomato_Early_blight
- Tomato_healthy
```

## Benchmark Snapshot (Current Baseline)

```text
- Overall Test Accuracy: ~94.26% across the 5-class subset
- Per-Class Highlights: Strong classification on Tomato_healthy, Potato___Early_blight, Tomato_Early_blight, and Potato___Late_blight, with lighter sample counts on Potato___healthy.
```

## Setup & Run Guide (Windows PowerShell)

### 1. Create and activate virtual environment

```text
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```text
python -m pip install -r .\requirements.txt
```

### 3. Prepare train / validation / test split

```text
python .\src\prepare_data.py
```

### 4. Train the lightweight model

```text
python .\src\train.py
```

### 4. Evaluate on the test set

```text
python .\src\evaluate.py
```

### 5. Generate sample heatmap

```text
python .\src\gradcam.py
```

### 6. Export lightweight edge bundle

```text
python .\src\export_light.py
```

### 7. Launch the desktop application

```text
python .\app\app.py
```