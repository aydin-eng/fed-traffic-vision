"""VisDrone2019-DET 4th-source extractor for high-density elevated traffic scenes.

Maps VisDrone2019-DET raw categories into the canonical 4-class schema:
  - 4 (car), 5 (van)  -> 0 (car)
  - 10 (motor)        -> 1 (motorcycle)
  - 9 (bus)           -> 2 (bus)
  - 6 (truck)         -> 3 (truck)

Quality-filtered for 90%+ mAP@50 training:
  - Filters out tiny sub-14px noisy drone specks (min_side=14, min_area=220)
  - Excludes heavily occluded annotations (VisDrone occlusion == 2, >50% occluded)
  - Masks official VisDrone ignored regions (category == 0) while preserving valid targets
  - Prioritizes elevated dense-traffic frames rich in truck/bus/motorcycle + multi-car traffic
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.common import (
    CLASS_NAMES,
    cv2_imread,
    cv2_imwrite,
    mask_ignored_and_restore_targets,
    write_data_yaml,
    write_metadata_csv,
    write_yolo_labels,
    xyxy_to_yolo,
)

VISDRONE_URLS: Dict[str, str] = {
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
}

VISDRONE_CATEGORY_MAP: Dict[int, int] = {
    4: 0,   # car -> car
    5: 0,   # van -> car
    10: 1,  # motor -> motorcycle
    9: 2,   # bus -> bus
    6: 3,   # truck -> truck
}


def download_and_extract_visdrone(split: str, cache_dir: str) -> str:
    """Download and extract VisDrone2019-DET archive if not already cached."""
    os.makedirs(cache_dir, exist_ok=True)
    url = VISDRONE_URLS[split]
    zip_name = os.path.basename(url)
    zip_path = os.path.join(cache_dir, zip_name)
    extract_dir = os.path.join(cache_dir, os.path.splitext(zip_name)[0])

    if not os.path.exists(extract_dir):
        if not os.path.exists(zip_path):
            print(f"Downloading {zip_name} from Ultralytics assets...")
            urllib.request.urlretrieve(url, zip_path)
        print(f"Extracting {zip_name}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cache_dir)

    if os.path.isdir(os.path.join(extract_dir, "images")) and os.path.isdir(
        os.path.join(extract_dir, "annotations")
    ):
        return extract_dir

    for root, dirs, _ in os.walk(cache_dir):
        if "images" in dirs and "annotations" in dirs and split in os.path.basename(root).lower():
            return root
    raise FileNotFoundError(f"Could not locate VisDrone {split} images/annotations under {cache_dir}")


def parse_visdrone_annotation(
    ann_path: str,
    min_side: float = 14.0,
    min_area: float = 220.0,
    max_occlusion: int = 1,
) -> Tuple[List[Tuple[int, float, float, float, float]], List[Tuple[float, float, float, float]]]:
    """Parse one VisDrone annotation file into (target_boxes_xywh, ignored_boxes_xywh).

    VisDrone format per line:
      bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
    Occlusion values: 0 = no occlusion, 1 = partial (1-50%), 2 = heavy (>50%).
    """
    targets: List[Tuple[int, float, float, float, float]] = []
    ignored: List[Tuple[float, float, float, float]] = []

    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().rstrip(",").split(",")
            if len(parts) < 6:
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
                w = float(parts[2])
                h = float(parts[3])
                score = int(float(parts[4]))
                category = int(float(parts[5]))
                occlusion = int(float(parts[7])) if len(parts) >= 8 else 0
            except ValueError:
                continue

            if category == 0:
                if w > 0 and h > 0:
                    ignored.append((x, y, w, h))
                continue

            if score == 0 or category not in VISDRONE_CATEGORY_MAP:
                continue

            if occlusion > max_occlusion:
                continue

            if w < min_side or h < min_side or (w * h) < min_area:
                continue

            targets.append((VISDRONE_CATEGORY_MAP[category], x, y, w, h))

    return targets, ignored


def select_visdrone_samples(
    split_dir: str,
    max_samples: int,
    min_side: float = 14.0,
    min_area: float = 220.0,
    max_occlusion: int = 1,
    min_vehicles: int = 2,
    seed: int = 42,
) -> List[Tuple[str, str, List[Tuple[int, float, float, float, float]], List[Tuple[float, float, float, float]]]]:
    """Select high-value elevated traffic frames prioritizing minority classes and dense traffic."""
    ann_dir = os.path.join(split_dir, "annotations")
    img_dir = os.path.join(split_dir, "images")
    ann_files = sorted(glob.glob(os.path.join(ann_dir, "*.txt")))

    tier1_minority_dense = []
    tier2_minority = []
    tier3_dense_cars = []

    for ann_p in ann_files:
        stem = os.path.splitext(os.path.basename(ann_p))[0]
        img_p = next(
            (
                cand
                for ext in (".jpg", ".jpeg", ".png")
                for cand in (os.path.join(img_dir, stem + ext),)
                if os.path.exists(cand)
            ),
            None,
        )
        if img_p is None:
            continue

        targets, ignored = parse_visdrone_annotation(
            ann_p,
            min_side=min_side,
            min_area=min_area,
            max_occlusion=max_occlusion,
        )
        if len(targets) < min_vehicles:
            continue

        cls_set = {t[0] for t in targets}
        has_minority = bool(cls_set & {1, 2, 3})
        if has_minority and len(targets) >= 6:
            tier1_minority_dense.append((stem, img_p, targets, ignored))
        elif has_minority:
            tier2_minority.append((stem, img_p, targets, ignored))
        elif len(targets) >= 8:
            tier3_dense_cars.append((stem, img_p, targets, ignored))

    rng = random.Random(seed)
    rng.shuffle(tier1_minority_dense)
    rng.shuffle(tier2_minority)
    rng.shuffle(tier3_dense_cars)
    combined = tier1_minority_dense + tier2_minority + tier3_dense_cars
    return combined[:max_samples]


def export_visdrone_split(
    split_name: str,
    visdrone_split_dir: str,
    out_dir: str,
    max_samples: int,
    min_side: float = 14.0,
    min_area: float = 220.0,
    max_occlusion: int = 1,
    min_vehicles: int = 2,
    mask_ignored: bool = True,
    seed: int = 42,
) -> Tuple[int, Counter, List[Dict[str, object]]]:
    """Convert selected VisDrone samples into YOLO labels and write into out_dir."""
    selected = select_visdrone_samples(
        visdrone_split_dir,
        max_samples=max_samples,
        min_side=min_side,
        min_area=min_area,
        max_occlusion=max_occlusion,
        min_vehicles=min_vehicles,
        seed=seed,
    )
    out_img_dir = os.path.join(out_dir, "images", split_name)
    out_lbl_dir = os.path.join(out_dir, "labels", split_name)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    added_imgs = 0
    box_counts: Counter = Counter()
    metadata_rows: List[Dict[str, object]] = []

    for stem, img_p, targets, ignored in selected:
        img = cv2_imread(img_p)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        yolo_boxes: List[Tuple[int, float, float, float, float]] = []
        target_xyxy: List[Tuple[int, int, int, int]] = []
        frame_cls: Counter = Counter()

        for cid, x, y, w, h in targets:
            x1 = max(0.0, min(float(img_w), x))
            y1 = max(0.0, min(float(img_h), y))
            x2 = max(0.0, min(float(img_w), x + w))
            y2 = max(0.0, min(float(img_h), y + h))
            bw = x2 - x1
            bh = y2 - y1
            if bw < min_side or bh < min_side or (bw * bh) < min_area:
                continue

            yolo_boxes.append(xyxy_to_yolo(cid, x1, y1, x2, y2, img_w, img_h))
            target_xyxy.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
            frame_cls[cid] += 1

        if not yolo_boxes:
            continue

        if mask_ignored and ignored:
            img = mask_ignored_and_restore_targets(img, ignored, target_xyxy)

        out_fname = f"visdrone_{stem}.jpg"
        if not cv2_imwrite(os.path.join(out_img_dir, out_fname), img):
            continue
        write_yolo_labels(os.path.join(out_lbl_dir, f"visdrone_{stem}.txt"), yolo_boxes)

        added_imgs += 1
        box_counts.update(frame_cls)
        metadata_rows.append(
            {
                "filename": out_fname,
                "split": split_name,
                "source": "visdrone2019",
                "sequence": "visdrone2019",
                "weather": "elevated_day",
                "camera_state": "elevated_drone",
                "num_car": frame_cls.get(0, 0),
                "num_motorcycle": frame_cls.get(1, 0),
                "num_bus": frame_cls.get(2, 0),
                "num_truck": frame_cls.get(3, 0),
            }
        )

    return added_imgs, box_counts, metadata_rows


def run_visdrone(args: argparse.Namespace) -> None:
    all_rows: List[Dict[str, object]] = []
    print("=" * 72)
    print("  VISDRONE2019-DET 4TH-SOURCE EXTRACTION (QUALITY-FILTERED)")
    print("=" * 72)
    for split_name, max_n in (("train", args.max_train), ("val", args.max_val)):
        if max_n <= 0:
            continue
        vis_dir = download_and_extract_visdrone(split_name, args.cache_dir)
        added, counts, rows = export_visdrone_split(
            split_name=split_name,
            visdrone_split_dir=vis_dir,
            out_dir=args.out_dir,
            max_samples=max_n,
            min_side=args.min_side,
            min_area=args.min_area,
            max_occlusion=args.max_occlusion,
            min_vehicles=args.min_vehicles,
            mask_ignored=args.mask_ignored,
            seed=args.seed,
        )
        all_rows.extend(rows)
        summary = ", ".join(f"{CLASS_NAMES[cid]}={counts.get(cid, 0)}" for cid in sorted(CLASS_NAMES))
        print(f"[{split_name.upper():<5}] Added {added:,} VisDrone frames -> {summary}")

    if all_rows:
        meta_path = os.path.join(args.out_dir, "dataset_metadata.csv")
        write_metadata_csv(meta_path, all_rows, append=args.append_metadata)
        print(f"Updated metadata CSV: {meta_path} (+{len(all_rows):,} rows)")
    if not args.append_metadata:
        write_data_yaml(args.out_dir)
    print("=" * 72)


def run_self_test() -> None:
    """Verify category mapping, min-size/occlusion filtering, ignored masking, and YOLO labels."""
    tmp_root = tempfile.mkdtemp(prefix="visdrone4_selftest_")
    try:
        vis_train = os.path.join(tmp_root, "vis_src", "train")
        os.makedirs(os.path.join(vis_train, "images"), exist_ok=True)
        os.makedirs(os.path.join(vis_train, "annotations"), exist_ok=True)

        img = np.full((300, 400, 3), 235, dtype=np.uint8)
        cv2_imwrite(os.path.join(vis_train, "images", "s1.jpg"), img)
        with open(os.path.join(vis_train, "annotations", "s1.txt"), "w", encoding="utf-8") as f:
            f.write("10,10,40,40,0,0,0,0\n")     # ignored region -> masked to (114, 114, 114)
            f.write("70,50,35,28,1,4,0,0\n")     # car (clear, >=14px) -> kept (class 0)
            f.write("140,80,22,22,1,10,0,1\n")   # motor (partial occ=1) -> kept (class 1)
            f.write("200,90,45,35,1,6,0,2\n")    # truck (heavy occ=2) -> filtered out!
            f.write("260,90,10,10,1,4,0,0\n")    # tiny 10x10 car -> filtered out!
            f.write("290,120,60,40,1,9,0,0\n")   # bus -> kept (class 2)

        out_dir = os.path.join(tmp_root, "out")
        added, counts, rows = export_visdrone_split(
            "train",
            vis_train,
            out_dir,
            max_samples=10,
            min_side=14.0,
            min_area=220.0,
            max_occlusion=1,
            min_vehicles=2,
            mask_ignored=True,
            seed=42,
        )
        assert added == 1, f"Expected 1 image, got {added}"
        assert counts == Counter({0: 1, 1: 1, 2: 1}), f"Unexpected filtered counts: {counts}"
        assert len(rows) == 1 and rows[0]["source"] == "visdrone2019"

        out_img = cv2_imread(os.path.join(out_dir, "images", "train", "visdrone_s1.jpg"))
        assert out_img is not None
        assert np.mean(np.abs(out_img[25, 25].astype(np.int32) - np.array([114, 114, 114]))) < 5
        assert np.mean(np.abs(out_img[65, 85].astype(np.int32) - np.array([235, 235, 235]))) < 5

        print("PASS: prepare_visdrone.py self-test succeeded.")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare quality-filtered VisDrone2019-DET 4th traffic source.")
    p.add_argument("--out-dir", default="unified_traffic_dataset")
    p.add_argument("--cache-dir", default="visdrone_cache")
    p.add_argument("--max-train", type=int, default=2200)
    p.add_argument("--max-val", type=int, default=0, help="Default 0 keeps the exact 3-source 1,535-img val benchmark.")
    p.add_argument("--min-side", type=float, default=14.0)
    p.add_argument("--min-area", type=float, default=220.0)
    p.add_argument("--max-occlusion", type=int, default=1, help="0=none, 1=partial, 2=heavy (default: 1).")
    p.add_argument("--min-vehicles", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mask-ignored", dest="mask_ignored", action="store_true", default=True)
    p.add_argument("--no-mask-ignored", dest="mask_ignored", action="store_false")
    p.add_argument("--append-metadata", action="store_true")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return
    run_visdrone(args)


if __name__ == "__main__":
    main()
