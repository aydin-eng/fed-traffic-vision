# 🚦 Fed-Traffic-Vision: Multi-Source Traffic Vehicle Detection & Cross-Domain Federated Learning
## 🎓 Undergraduate Graduation Thesis Project

**Fed-Traffic-Vision** is a modular deep learning framework that unifies **three complementary public traffic datasets** to address class imbalance and domain shift in real-world traffic surveillance cameras, serving as the foundation for **Flower (`flwr`)**–based **Cross-Domain Federated Learning**.

[![Open In Colab (Phase 1: 3-Source YOLO11s)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/01_centralized_3source_yolo11s.ipynb)
[![Open In Colab (Phase 1.5: 4-Source YOLO11m 960px)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydin-eng/fed-traffic-vision/blob/main/notebooks/02_centralized_4source_yolo11m_960.ipynb)
[![YOLO11](https://img.shields.io/badge/Model-YOLO11s%20%7C%20YOLO11m-orange.svg)](https://docs.ultralytics.com/)
[![Flower FL](https://img.shields.io/badge/Federated-Flower-blueviolet.svg)](https://flower.ai/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

---

## 🧩 3-Source Data Architecture & Unified 4-Class Schema

All sources are harmonized into a canonical 4-class YOLO schema (`car`, `motorcycle`, `bus`, `truck`), while preserving source, camera sequence, and weather metadata for every frame in `dataset_metadata.csv`:

| Class ID | Class | UA-DETRAC | MIO-TCD Localization | COCO 2017 |
|---:|---|---|---|---|
| **0** | `car` | `car`, `van` | `car`, `work_van`, `pickup_truck` | `car` |
| **1** | `motorcycle` | *(none)* | **`motorcycle`** | **`motorcycle`** |
| **2** | `bus` | `bus` | **`bus`** | **`bus`** |
| **3** | `truck` | `others` | **`single_unit_truck`, `articulated_truck`** | **`truck`** |

---

## 🌐 Two-Semester Project Roadmap

### Semester 1: Multi-Source Centralized Detector Optimization (Active — **90.65% mAP@50 Achieved**)
* **UA-DETRAC (`src/data/prepare_detrac.py`):** Video-level zero-leakage stratified splitting, class-aware adaptive frame sampling (dense on `truck` & `bus`), and `<ignored_region>` masking.
* **MIO-TCD Localization (`src/data/prepare_miotcd.py`):** Minority-prioritized extraction (`motorcycle`, `single_unit_truck`, `articulated_truck`) from 137,743 North American fixed highway/intersection CCTV frames.
* **COCO 2017 Targeted Subset (`src/data/prepare_coco_subset.py`):** Downloads only the 241 MB annotation bundle and fetches selected minority-vehicle street images in parallel without downloading the full 18 GB archive.
* **VisDrone2019-DET Quality-Filtered (`src/data/prepare_visdrone.py`):** Adds 2,200 elevated/overpass high-density highway scenes while filtering sub-14px noisy specks and heavily occluded (`occlusion == 2`) boxes.
* **Next Optimization Steps (Semester 1 Target: 92%+ mAP@50):** Stage-2 `960px` warm fine-tune from the `90.65%` `YOLO11m` checkpoint with targeted `motorcycle`/`bus` occlusion augmentation and `car↔truck` label auditing.

### Semester 2: Cross-Domain Federated Learning with Flower (`flwr`)
Each dataset domain naturally models a realistic **Non-IID Federated Learning Client**:
* **Client 1 (`ua_detrac`):** East Asian highway CCTV cameras (4 weather domains: `sunny`, `cloudy`, `night`, `rainy`)
* **Client 2 (`mio_tcd`):** North American highway/intersection CCTV cameras (heavy commercial trucks & motorcycles)
* **Client 3 (`coco2017`):** General street-level / multi-angle traffic cameras
* **Client 4 (`visdrone2019`):** Elevated overpass / aerial high-density highway cameras

Raw camera images remain local on each client; only model parameter updates are aggregated on the central server via **FedAvg / FedProx**.

---

## 🧪 Comprehensive Traffic Data Augmentation (12-Recipe Engine)

To strengthen underrepresented vehicle classes exclusively within the **`train`** split of the unified 3-source vehicle pool (`8,810` train, `1,535` val, `2,397` test)—without touching validation or test ground truth—[src/data/augment_minority.py](src/data/augment_minority.py) implements **12 traffic-camera-specific augmentation recipes**:

* **Geometric & Camera Tilt:** `hflip` (horizontal mirror), `safe_zoom` (`1.12x` center zoom with bounding-box area retention filtering), `mild_rotate_occ` (`±4.5°` camera tilt with exact corner AABB projection + safe roadside occlusion patches never covering >35% of any vehicle box)
* **Weather & Lighting:** `night_lowlight` (gamma darkening + ISO noise), `sun_glare` (daylight highlight glare), `rain_streaks` (angled synthetic rain), `fog_haze` (atmospheric scattering), `overpass_shadow` (roadway bridge shadow band)
* **Sensor & Compound:** `motion_blur`, `cctv_degrade` (sensor Gaussian noise + JPEG Q=45 compression artifacts), `hsv_shift`, `combo_night_flip`
* **Tiered Class Balancing:** **+2 copies** for frames containing `motorcycle` or `bus`, **+1 copy** for `truck`-only minority frames, **0 copies** for `car`-only frames.

![12-Recipe Traffic Augmentation Preview](docs/augmentation_preview.jpg)

| Class | Raw Train Boxes | **Augmented Train Boxes** | Gain | `car:class` Ratio (Before → After) |
|---|---:|---:|---:|---|
| **`car`** | 33,153 | **83,353** | 2.51× | — |
| **`motorcycle`** | 3,497 | **10,488** | **3.00×** | `9.48:1 → 7.95:1` |
| **`bus`** | 3,184 | **9,534** | **2.99×** | `10.41:1 → 8.74:1` |
| **`truck`** | 6,667 | **14,725** | **2.21×** | `4.97:1 → 5.66:1` |
| **Total Train Images** | **8,810** | **21,908** *(+13,098)* | **2.49×** | `val` (`1,535`) & `test` (`2,397`) untouched |

---

## 🏆 Phase 1.5 Results (LATEST): 4-Source `YOLO11m @ 800px` (**90.65% mAP@50**)

Combining the 3-source pool (`UA-DETRAC + MIO-TCD + COCO 2017`) with **2,200 quality-filtered VisDrone2019** elevated highway frames and upgrading to **`YOLO11m` (20.1M params)** (`35 epochs`, `imgsz=800`, `batch=12`, `nbs=64`) broke past the **90% mAP@50** milestone on the exact same 1,535-image multi-source validation benchmark while doubling real-world dense highway detections (`29 → 60 vehicles`).

### Weekly Progression (Last Week Baseline → Latest 4-Source `YOLO11m`)

| Stage / Model | Training Data | Overall **mAP@50** | **mAP@50-95** | `car` | `motorcycle` | `bus` | `truck` | `test_photo.jpg` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **v1 Baseline** (`YOLO11n`, 640px) | UA-DETRAC only | 68.4% | 49.1% | 86.3% | 0.0% | 81.5% | 37.4% | 31 vehicles (`0 bus`) |
| **Phase 1** (`YOLO11s`, 800px) | 3-Source (DETRAC + MIO-TCD + COCO) | 87.79% | 67.36% | 93.97% | 83.96% | 93.40% | 79.83% | 29–32 vehicles (`3 bus`) |
| **Phase 1.5 — Standard** (`YOLO11m`, 800px) | **4-Source (+ VisDrone filtered)** | **89.96%** | **68.74%** | **94.97%** | **83.97%** | **94.55%** | **86.35%** | 56 vehicles (`4 bus`) |
| **Phase 1.5 — TTA / SAHI** (`YOLO11m`, 800px) | **4-Source (+ VisDrone filtered)** | **90.65%** | **69.69%** | **94.99%** | **84.48%** | **95.54%** | **87.58%** | **60 vehicles (`4 bus`, `15 truck`)** |

### Visual 1-Week Evolution on Unseen Dense Highway (`test_photo.jpg`)

![Weekly Model Evolution — v1 UA-DETRAC vs Phase 1 3-Source vs Phase 1.5 4-Source YOLO11m](docs/phase1_5_results/weekly_evolution_comparison.jpg)

### Phase 1.5 Training Curves & Normalized Confusion Matrix (`YOLO11m`, 4-Source)

| Training & Validation Curves (35 Epochs) | Normalized Confusion Matrix |
|---|---|
| ![Phase 1.5 Training Curves](docs/phase1_5_results/results.png) | ![Phase 1.5 Confusion Matrix](docs/phase1_5_results/confusion_matrix_normalized.png) |

---

## 📊 Phase 1 Results: 3-Source Centralized YOLO11s Baseline

Trained on Google Colab **Tesla T4** (`imgsz=800`, `batch=24`, `cls=0.8`, `mosaic=1.0`, `mixup=0.15`, `copy_paste=0.15`, `cos_lr=True`, `patience=15`) over the **21,908** augmented training images and evaluated on the untouched **1,535** multi-source validation split (`635` UA-DETRAC, `600` MIO-TCD, `300` COCO 2017; **8,917** ground-truth boxes). Training converged cleanly and early-stopped at epoch 38 (**best weights at epoch 23**).

### Per-Class Validation Performance (`best.pt`, `imgsz=800`)

| Class | Val Images | Val Boxes | Precision | Recall | **mAP@50** | **mAP@50-95** |
|---|---:|---:|---:|---:|---:|---:|
| **`car`** | 1,248 | 6,670 | 0.9086 | 0.9126 | **0.9397** | **0.7068** |
| **`motorcycle`** | 377 | 562 | 0.8892 | 0.7424 | **0.8396** | **0.5307** |
| **`bus`** | 429 | 614 | 0.8756 | 0.9186 | **0.9340** | **0.8262** |
| **`truck`** | 903 | 1,071 | 0.8554 | 0.7003 | **0.7983** | **0.6308** |
| **ALL (Mean)** | **1,535** | **8,917** | **0.8822** | **0.8184** | **0.8779** | **0.6736** |

### Real-World Unseen Test Photo Inference (`test_photo.jpg`)

Evaluated directly on an independent, high-density multi-lane highway scene ([`test_photo.jpg`](test_photo.jpg)) using [`src/infer_test_photo.py`](src/infer_test_photo.py) (`imgsz=800`, `conf=0.25`, `iou=0.45`, `agnostic_nms=True`):

* **Total Vehicles Detected:** **32** (`20` `car` avg conf `0.605`, `9` `truck` avg conf `0.484`, `3` `bus` avg conf `0.512`, `0` `motorcycle`)
* Structured detection output saved to [`docs/test_photo_detections.json`](docs/test_photo_detections.json) and standalone annotated prediction to [`docs/test_photo_prediction.jpg`](docs/test_photo_prediction.jpg).

![Test Photo Comparison — Original vs YOLO11s 3-Source Prediction](docs/test_photo_comparison.jpg)

### Training Curves & Normalized Confusion Matrix

| Training & Validation Curves | Normalized Confusion Matrix |
|---|---|
| ![Training Curves](docs/phase1_results/results.png) | ![Confusion Matrix](docs/phase1_results/confusion_matrix_normalized.png) |

---

## 📁 Directory Structure

```text
fed-traffic-vision/
├── configs/
│   └── dataset_schema.yaml                 # Canonical 4-class schema & 3-source mappings
├── src/
│   ├── data/
│   │   ├── common.py                       # Unicode I/O, masking, YOLO & metadata helpers
│   │   ├── prepare_detrac.py               # UA-DETRAC adaptive & masked extractor
│   │   ├── prepare_miotcd.py               # MIO-TCD Localization extractor
│   │   ├── prepare_coco_subset.py          # COCO 2017 targeted minority fetcher
│   │   ├── prepare_visdrone.py             # Quality-filtered VisDrone2019 4th-source extractor
│   │   ├── augment_minority.py             # Train-only 12-recipe traffic augmentation engine
│   │   └── build_unified_dataset.py        # Multi-source unified dataset orchestrator
│   ├── federated/                          # Phase 2: Flower FL client/server modules
│   └── infer_test_photo.py                 # Standalone inference & comparison visualizer
├── docs/
│   ├── augmentation_preview.jpg            # Visual 3x4 grid of traffic augmentation recipes
│   ├── augmentation_report.json            # Per-class and ratio augmentation report
│   ├── test_photo_prediction.jpg           # Annotated YOLO11s prediction on test_photo.jpg
│   ├── test_photo_comparison.jpg           # Side-by-side Original vs Prediction figure
│   ├── test_photo_detections.json          # Structured bounding-box & confidence report
│   └── phase1_results/                     # Phase 1 training plots & per_class_metrics.json
├── notebooks/
│   ├── 01_centralized_3source_yolo11s.ipynb     # Phase 1: Colab T4 3-source YOLO11s (87.79% mAP@50)
│   └── 02_centralized_4source_yolo11m_960.ipynb # Phase 1.5: 4-source YOLO11m @ 960px (90%+ target)
├── test_samples/
│   └── user_test_photo.jpg                 # Independent real-world traffic test image
├── test_photo.jpg                          # User-supplied highway test image
├── detrac_xml_annotations.zip              # Official UA-DETRAC XML annotation archive
├── requirements.txt
└── README.md
```
