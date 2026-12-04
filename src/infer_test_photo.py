"""Run trained YOLO11s 3-source traffic detector on a test image and export visual results."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

# Distinct, high-contrast BGR colors per traffic class
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "car": (255, 178, 50),        # Vivid sky blue
    "motorcycle": (80, 127, 255), # Coral orange
    "bus": (60, 210, 80),         # Emerald green
    "truck": (65, 65, 245),       # Crimson red
}

CLASS_ORDER = ["car", "motorcycle", "bus", "truck"]


def load_image_unicode(path: Path) -> np.ndarray:
    """Read image safely on Windows paths containing non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not decode image: {path}")
    return img


def save_image_unicode(path: Path, img: np.ndarray, quality: int = 95) -> None:
    """Write image safely on Windows paths containing non-ASCII characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    buf.tofile(str(path))


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[dict],
    render_scale: int = 2,
) -> np.ndarray:
    """Draw clean, thesis-grade bounding boxes and compact confidence labels."""
    h0, w0 = image_bgr.shape[:2]
    if render_scale > 1:
        canvas = cv2.resize(
            image_bgr,
            (w0 * render_scale, h0 * render_scale),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        canvas = image_bgr.copy()

    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 460)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(h, w) / 2150.0)
    font_thick = 1

    # Draw all boxes first, then draw compact labels on top so boxes don't cut through text
    sorted_dets = sorted(
        detections,
        key=lambda d: (d["bbox_xyxy"][2] - d["bbox_xyxy"][0]) * (d["bbox_xyxy"][3] - d["bbox_xyxy"][1]),
        reverse=True,
    )

    for det in sorted_dets:
        x1, y1, x2, y2 = [int(round(v * render_scale)) for v in det["bbox_xyxy"]]
        color = CLASS_COLORS_BGR.get(det["class_name"], (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

    for det in sorted_dets:
        x1, y1, x2, y2 = [int(round(v * render_scale)) for v in det["bbox_xyxy"]]
        cls_name = det["class_name"]
        conf = det["confidence"]
        color = CLASS_COLORS_BGR.get(cls_name, (200, 200, 200))

        label = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
        pad_x, pad_y = 4, 2
        lbl_y1 = max(0, y1 - th - baseline - 2 * pad_y)
        lbl_y2 = lbl_y1 + th + baseline + 2 * pad_y
        lbl_x1 = max(0, min(x1, w - tw - 2 * pad_x - 1))
        lbl_x2 = min(w - 1, lbl_x1 + tw + 2 * pad_x)

        cv2.rectangle(canvas, (lbl_x1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        txt_color = (15, 15, 15) if lum > 155 else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (lbl_x1 + pad_x, lbl_y2 - baseline - pad_y),
            font,
            font_scale,
            txt_color,
            font_thick,
            lineType=cv2.LINE_AA,
        )

    return canvas


def build_comparison_figure(
    orig_bgr: np.ndarray,
    pred_bgr: np.ndarray,
    counts: dict[str, int],
    mean_confs: dict[str, float],
    conf_thresh: float,
    imgsz: int,
    out_path: Path,
    model_label: str = "YOLO11m 4-Source",
    augment: bool = False,
) -> None:
    """Create a publication-ready side-by-side Original vs Prediction figure."""
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    pred_rgb = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    axes[0].imshow(orig_rgb)
    axes[0].set_title("Input Test Photo (Unseen Traffic Scene)", color="#f8fafc", fontsize=13, fontweight="bold", pad=10)
    axes[0].axis("off")

    total = sum(counts.values())
    tta_suffix = " + TTA" if augment else ""
    axes[1].imshow(pred_rgb)
    axes[1].set_title(
        f"{model_label}{tta_suffix} (imgsz={imgsz}, conf≥{conf_thresh:.2f}) — {total} Vehicles Detected",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    axes[1].axis("off")

    # Summary strip along the bottom
    summary_parts = []
    for cls in CLASS_ORDER:
        cnt = counts.get(cls, 0)
        if cnt > 0:
            summary_parts.append(f"{cls}: {cnt} (avg conf {mean_confs[cls]:.2f})")
        else:
            summary_parts.append(f"{cls}: 0")
    footer = (
        "Primary 4-Source Model (UA-DETRAC + MIO-TCD + COCO 2017 + VisDrone2019)  |  "
        + "   •   ".join(summary_parts)
    )
    fig.text(
        0.5,
        0.025,
        footer,
        ha="center",
        va="center",
        fontsize=10.5,
        color="#e2e8f0",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#1e293b", edgecolor="#334155", linewidth=1.0),
    )

    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained 4-source YOLO11m traffic detector on a test image.")
    parser.add_argument("--weights", type=Path, default=Path("runs/yolo11m_4source_800/weights/best.pt"))
    parser.add_argument("--image", type=Path, default=Path("test_photo.jpg"))
    parser.add_argument("--out-pred", type=Path, default=Path("docs/test_photo_prediction.jpg"))
    parser.add_argument("--out-comparison", type=Path, default=Path("docs/test_photo_comparison.jpg"))
    parser.add_argument("--out-json", type=Path, default=Path("docs/test_photo_detections.json"))
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--augment", action="store_true", help="Enable Ultralytics Test-Time Augmentation (TTA).")
    parser.add_argument("--model-label", type=str, default="YOLO11m 4-Source")
    args = parser.parse_args()

    orig_bgr = load_image_unicode(args.image)
    model = YOLO(str(args.weights))

    results = model.predict(
        source=orig_bgr,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        agnostic_nms=True,
        augment=args.augment,
        verbose=False,
    )
    res = results[0]
    names = res.names

    detections: list[dict] = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy_list = res.boxes.xyxy.cpu().tolist()
        conf_list = res.boxes.conf.cpu().tolist()
        cls_list = res.boxes.cls.cpu().tolist()
        for box, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            cid = int(cls_id)
            detections.append(
                {
                    "class_id": cid,
                    "class_name": str(names[cid]),
                    "confidence": round(float(conf), 4),
                    "bbox_xyxy": [round(float(v), 2) for v in box],
                }
            )

    detections.sort(key=lambda d: d["confidence"], reverse=True)

    counts_counter = Counter(d["class_name"] for d in detections)
    counts = {cls: counts_counter.get(cls, 0) for cls in CLASS_ORDER}
    mean_confs = {
        cls: round(
            float(np.mean([d["confidence"] for d in detections if d["class_name"] == cls])),
            4,
        )
        if counts[cls] > 0
        else 0.0
        for cls in CLASS_ORDER
    }

    pred_bgr = draw_detections(orig_bgr, detections)
    save_image_unicode(args.out_pred, pred_bgr)
    build_comparison_figure(
        orig_bgr=orig_bgr,
        pred_bgr=pred_bgr,
        counts=counts,
        mean_confs=mean_confs,
        conf_thresh=args.conf,
        imgsz=args.imgsz,
        out_path=args.out_comparison,
        model_label=args.model_label,
        augment=args.augment,
    )

    report = {
        "image": str(args.image).replace("\\", "/"),
        "image_size_hw": [int(orig_bgr.shape[0]), int(orig_bgr.shape[1])],
        "weights": str(args.weights).replace("\\", "/"),
        "inference_params": {
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "augment": args.augment,
        },
        "total_detections": len(detections),
        "counts_by_class": counts,
        "mean_confidence_by_class": mean_confs,
        "detections": detections,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Total detections: {len(detections)}")
    for cls in CLASS_ORDER:
        print(f"  - {cls:<10}: {counts[cls]:>3} (mean conf: {mean_confs[cls]:.3f})")
    print(f"Saved prediction:  {args.out_pred}")
    print(f"Saved comparison:  {args.out_comparison}")
    print(f"Saved JSON report: {args.out_json}")


if __name__ == "__main__":
    main()
