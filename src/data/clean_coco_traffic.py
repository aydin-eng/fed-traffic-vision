"""Remove non-traffic COCO 2017 outlier images (museum/showroom/parked motorcycle piles).

Error analysis across the 1,535-image validation split showed that COCO 2017 contains
non-traffic close-up motorcycle showroom/museum shots (normalized box area > 0.22) and
dense sidewalk parked motorcycle piles (>= 6 motorcycles with mean box area > 0.04).
Cleaning these outliers from the training split preserves real street-traffic samples
while preventing non-traffic noise from degrading road-camera precision/recall.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from pathlib import Path


def read_yolo_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            boxes.append(
                (
                    int(float(parts[0])),
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )
            )
    return boxes


def is_coco_non_traffic_outlier(
    boxes: list[tuple[int, float, float, float, float]],
    max_moto_area: float = 0.22,
    max_moto_pile: int = 6,
    pile_mean_area: float = 0.04,
) -> tuple[bool, str]:
    """Return (True, reason) if a COCO frame matches non-traffic motorcycle close-up/pile criteria."""
    moto_areas = [w * h for cid, _, _, w, h in boxes if cid == 1]
    if not moto_areas:
        return False, ""
    if max(moto_areas) > max_moto_area:
        return True, "giant_closeup_moto"
    if len(moto_areas) >= max_moto_pile and (sum(moto_areas) / len(moto_areas)) > pile_mean_area:
        return True, "parked_moto_pile"
    return False, ""


def clean_coco_split(
    dataset_dir: Path,
    split: str = "train",
    max_moto_area: float = 0.22,
    max_moto_pile: int = 6,
    pile_mean_area: float = 0.04,
    dry_run: bool = False,
) -> dict[str, int]:
    """Identify and optionally remove non-traffic COCO outlier frames from a split."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    coco_imgs = sorted(img_dir.glob("coco_*"))

    removed_files: set[str] = set()
    reason_counts = {"giant_closeup_moto": 0, "parked_moto_pile": 0}

    for img_p in coco_imgs:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        boxes = read_yolo_boxes(lbl_p)
        flagged, reason = is_coco_non_traffic_outlier(
            boxes,
            max_moto_area=max_moto_area,
            max_moto_pile=max_moto_pile,
            pile_mean_area=pile_mean_area,
        )
        if flagged:
            removed_files.add(img_p.name)
            reason_counts[reason] += 1
            if not dry_run:
                img_p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)

    meta_path = dataset_dir / "dataset_metadata.csv"
    if not dry_run and removed_files and meta_path.exists():
        with open(meta_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            kept_rows = [
                row
                for row in reader
                if not (row.get("split") == split and row.get("filename") in removed_files)
            ]
        with open(meta_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept_rows)

    stats = {
        "total_coco": len(coco_imgs),
        "removed": len(removed_files),
        "retained": len(coco_imgs) - len(removed_files),
        **reason_counts,
    }
    mode = "DRY-RUN" if dry_run else "CLEANED"
    print(
        f"[{mode}] split={split} | coco_total={stats['total_coco']} | "
        f"removed={stats['removed']} (closeup={stats['giant_closeup_moto']}, pile={stats['parked_moto_pile']}) | "
        f"retained={stats['retained']}"
    )
    return stats


def run_self_test() -> None:
    """Verify outlier detection, non-outlier retention, and metadata CSV filtering."""
    tmp = Path(tempfile.mkdtemp(prefix="coco_clean_test_"))
    try:
        (tmp / "images" / "train").mkdir(parents=True)
        (tmp / "labels" / "train").mkdir(parents=True)

        # 1. Giant closeup museum motorcycle (area 0.50 > 0.22) -> remove
        (tmp / "images" / "train" / "coco_001.jpg").write_bytes(b"x")
        (tmp / "labels" / "train" / "coco_001.txt").write_text("1 0.5 0.5 0.75 0.70\n", encoding="utf-8")

        # 2. Sidewalk parked pile (6 motos, each area 0.06 > 0.04) -> remove
        (tmp / "images" / "train" / "coco_002.jpg").write_bytes(b"x")
        (tmp / "labels" / "train" / "coco_002.txt").write_text(
            "\n".join("1 0.5 0.5 0.25 0.24" for _ in range(6)) + "\n",
            encoding="utf-8",
        )

        # 3. Normal street traffic with 2 small motorcycles + 2 cars -> keep
        (tmp / "images" / "train" / "coco_003.jpg").write_bytes(b"x")
        (tmp / "labels" / "train" / "coco_003.txt").write_text(
            "0 0.3 0.5 0.15 0.12\n0 0.7 0.5 0.14 0.11\n1 0.4 0.6 0.05 0.06\n1 0.6 0.6 0.05 0.06\n",
            encoding="utf-8",
        )

        # 4. Distant aerial highway with 7 tiny motorcycles (area 0.005 <= 0.04) -> keep!
        (tmp / "images" / "train" / "coco_004.jpg").write_bytes(b"x")
        (tmp / "labels" / "train" / "coco_004.txt").write_text(
            "\n".join("1 0.5 0.5 0.07 0.07" for _ in range(7)) + "\n",
            encoding="utf-8",
        )

        meta_path = tmp / "dataset_metadata.csv"
        with open(meta_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["filename", "split", "source"])
            writer.writeheader()
            for i in range(1, 5):
                writer.writerow({"filename": f"coco_00{i}.jpg", "split": "train", "source": "coco2017"})

        stats = clean_coco_split(tmp, split="train", dry_run=False)
        assert stats["removed"] == 2 and stats["retained"] == 2, stats
        assert not (tmp / "images" / "train" / "coco_001.jpg").exists()
        assert not (tmp / "images" / "train" / "coco_002.jpg").exists()
        assert (tmp / "images" / "train" / "coco_003.jpg").exists()
        assert (tmp / "images" / "train" / "coco_004.jpg").exists()

        with open(meta_path, "r", encoding="utf-8") as f:
            kept = [r["filename"] for r in csv.DictReader(f)]
        assert kept == ["coco_003.jpg", "coco_004.jpg"], kept
        print("PASS: clean_coco_traffic.py self-test succeeded.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Clean non-traffic COCO outlier frames from a YOLO split.")
    p.add_argument("--dataset-dir", type=Path, default=Path("unified_traffic_dataset"))
    p.add_argument("--split", default="train", help="Target split to clean (default: train; keeps val untouched).")
    p.add_argument("--max-moto-area", type=float, default=0.22)
    p.add_argument("--max-moto-pile", type=int, default=6)
    p.add_argument("--pile-mean-area", type=float, default=0.04)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    clean_coco_split(
        dataset_dir=args.dataset_dir,
        split=args.split,
        max_moto_area=args.max_moto_area,
        max_moto_pile=args.max_moto_pile,
        pile_mean_area=args.pile_mean_area,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
