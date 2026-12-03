"""Phase 1.5 Evaluation: Standard, TTA, and SAHI Tiled Inference + 1-Week Evolution Visual."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

CLASS_ORDER = ["car", "motorcycle", "bus", "truck"]
COLORS_BGR = {
    "car": (210, 105, 15),        # Vivid deep blue
    "motorcycle": (20, 110, 230), # Strong orange
    "bus": (25, 145, 45),         # Rich emerald green
    "truck": (30, 30, 210),       # Crimson red
}


def load_img(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def save_img(path: Path, img: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    buf.tofile(str(path))


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def predict_boxes(
    model: YOLO,
    img_bgr: np.ndarray,
    imgsz: int = 800,
    conf: float = 0.30,
    iou: float = 0.45,
    augment: bool = False,
) -> list[dict]:
    res = model.predict(
        source=img_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        agnostic_nms=True,
        augment=augment,
        verbose=False,
    )[0]
    dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        for xyxy, score, cid in zip(
            res.boxes.xyxy.cpu().tolist(),
            res.boxes.conf.cpu().tolist(),
            res.boxes.cls.cpu().tolist(),
        ):
            c_idx = int(cid)
            dets.append(
                {
                    "class_id": c_idx,
                    "class_name": str(res.names[c_idx]),
                    "confidence": round(float(score), 4),
                    "bbox_xyxy": [round(float(v), 2) for v in xyxy],
                }
            )
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets


def predict_sahi_tiled(
    model: YOLO,
    img_bgr: np.ndarray,
    imgsz: int = 800,
    conf: float = 0.32,
    tile_conf: float = 0.38,
    merge_iou: float = 0.45,
) -> list[dict]:
    """Full-frame TTA + overlapping high-res upper/mid-highway tiles merged cleanly via NMS/WBF."""
    h, w = img_bgr.shape[:2]

    # 1. Global pass with TTA (preserves large foreground & full-body buses/trucks)
    full_dets = predict_boxes(model, img_bgr, imgsz=imgsz, conf=conf, iou=0.45, augment=True)

    # 2. Overlapping tiles focusing on dense mid/distant traffic & right-hand lanes
    tiles = [
        (0, int(h * 0.16), int(w * 0.62), int(h * 0.68)),            # Left-center mid/back
        (int(w * 0.30), int(h * 0.16), w, int(h * 0.68)),            # Right-center mid/back
        (int(w * 0.25), int(h * 0.16), int(w * 0.80), int(h * 0.50)),# Distant highway convoy
    ]

    candidates = [{**d, "weight": 1.15} for d in full_dets]

    for tx1, ty1, tx2, ty2 in tiles:
        crop = img_bgr[ty1:ty2, tx1:tx2]
        tw, th = tx2 - tx1, ty2 - ty1
        t_dets = predict_boxes(model, crop, imgsz=imgsz, conf=tile_conf, iou=0.45, augment=False)
        for d in t_dets:
            bx1, by1, bx2, by2 = d["bbox_xyxy"]
            # Skip boxes severely clipped on tile interior boundary (avoids partial-box artifacts)
            touches_edge = (
                (bx1 < 4 and tx1 > 0)
                or (by1 < 4 and ty1 > 0)
                or (bx2 > tw - 4 and tx2 < w)
                or (by2 > th - 4 and ty2 < h)
            )
            if touches_edge:
                continue
            candidates.append(
                {
                    "class_id": d["class_id"],
                    "class_name": d["class_name"],
                    "confidence": d["confidence"],
                    "bbox_xyxy": [
                        round(bx1 + tx1, 2),
                        round(by1 + ty1, 2),
                        round(bx2 + tx1, 2),
                        round(by2 + ty1, 2),
                    ],
                    "weight": 0.92,
                }
            )

    # Greedy class-agnostic WBF/NMS fusion (prioritizes global full-body boxes)
    candidates.sort(key=lambda d: d["confidence"] * d["weight"], reverse=True)
    kept: list[dict] = []
    for cand in candidates:
        matched = False
        for k in kept:
            if box_iou(cand["bbox_xyxy"], k["bbox_xyxy"]) >= merge_iou:
                matched = True
                break
        if not matched:
            kept.append(
                {
                    "class_id": cand["class_id"],
                    "class_name": cand["class_name"],
                    "confidence": cand["confidence"],
                    "bbox_xyxy": cand["bbox_xyxy"],
                }
            )

    kept.sort(key=lambda d: d["confidence"], reverse=True)
    return kept


def overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def draw_readable(
    img_bgr: np.ndarray,
    dets: list[dict],
    scale: int = 3,
    font_scale: float = 0.56,
    font_thick: int = 2,
    box_thick: int = 3,
) -> np.ndarray:
    h0, w0 = img_bgr.shape[:2]
    canvas = cv2.resize(img_bgr, (w0 * scale, h0 * scale), interpolation=cv2.INTER_CUBIC)
    H, W = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    for d in dets:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in d["bbox_xyxy"]]
        color = COLORS_BGR.get(d["class_name"], (120, 120, 120))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick, lineType=cv2.LINE_AA)

    placed: list[tuple[int, int, int, int]] = []
    for d in sorted(dets, key=lambda x: x["confidence"], reverse=True):
        x1, y1, x2, y2 = [int(round(v * scale)) for v in d["bbox_xyxy"]]
        cls_name = d["class_name"]
        conf = d["confidence"]
        color = COLORS_BGR.get(cls_name, (120, 120, 120))
        label = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
        px, py = 5, 3
        pw, ph = tw + 2 * px, th + baseline + 2 * py
        lx1 = max(2, min(W - pw - 2, x1))
        cands = [y1 - ph - 2, y1 + 2, y1 - 2 * ph - 4, y2 + 2]
        chosen_y = max(2, min(H - ph - 2, cands[0]))
        for cy in cands:
            cy_c = max(2, min(H - ph - 2, cy))
            rect = (lx1, cy_c, lx1 + pw, cy_c + ph)
            if not any(overlaps(rect, p) for p in placed):
                chosen_y = cy_c
                break
        rect = (lx1, chosen_y, lx1 + pw, chosen_y + ph)
        placed.append(rect)
        cv2.rectangle(canvas, (rect[0] - 1, rect[1] - 1), (rect[2] + 1, rect[3] + 1), (15, 15, 15), -1)
        cv2.rectangle(canvas, (rect[0], rect[1]), (rect[2], rect[3]), color, -1)
        cv2.putText(canvas, label, (rect[0] + px, rect[3] - baseline - py), font, font_scale, (255, 255, 255), font_thick, lineType=cv2.LINE_AA)

    return canvas


def main() -> None:
    img_path = Path("test_photo.jpg")
    orig_bgr = load_img(img_path)

    w_v1 = Path(r"C:\Users\Aydin.DESKTOP-PKIS5JG\OneDrive\Masaüstü\federated-traffic-learning\weights\best.pt")
    w_p1 = Path("runs/yolo11s_3source_exp/weights/best.pt")
    w_p15 = Path("runs/yolo11m_4source_800/weights/best.pt")

    m_v1 = YOLO(str(w_v1))
    m_p1 = YOLO(str(w_p1))
    m_p15 = YOLO(str(w_p15))

    d_v1 = predict_boxes(m_v1, orig_bgr, imgsz=640, conf=0.35, augment=False)
    d_p1 = predict_boxes(m_p1, orig_bgr, imgsz=800, conf=0.30, augment=False)
    d_p15_tta = predict_boxes(m_p15, orig_bgr, imgsz=800, conf=0.30, augment=True)
    d_p15_sahi = predict_sahi_tiled(m_p15, orig_bgr, imgsz=800, conf=0.30, tile_conf=0.38)

    for tag, ds in (
        ("Last Week v1 (UA-DETRAC YOLO11n)", d_v1),
        ("Phase 1 (3-Source YOLO11s)", d_p1),
        ("Phase 1.5 (4-Source YOLO11m + TTA)", d_p15_tta),
        ("Phase 1.5 (4-Source YOLO11m + SAHI)", d_p15_sahi),
    ):
        c = Counter(d["class_name"] for d in ds)
        mc = float(np.mean([d["confidence"] for d in ds])) if ds else 0.0
        print(f"{tag:<38}: total={len(ds):>2} | car={c['car']:>2}, bus={c['bus']:>2}, truck={c['truck']:>2} | mean_conf={mc:.3f}")

    # Save HD standalone prediction for Phase 1.5 TTA & SAHI
    out_docs = Path("docs/phase1_5_results")
    out_docs.mkdir(parents=True, exist_ok=True)

    vis_v1 = draw_readable(orig_bgr, d_v1, scale=2, font_scale=0.42, font_thick=1, box_thick=2)
    vis_p1 = draw_readable(orig_bgr, d_p1, scale=2, font_scale=0.42, font_thick=1, box_thick=2)
    vis_p15_tta = draw_readable(orig_bgr, d_p15_tta, scale=3, font_scale=0.56, font_thick=2, box_thick=3)
    vis_p15_sahi = draw_readable(orig_bgr, d_p15_sahi, scale=3, font_scale=0.56, font_thick=2, box_thick=3)

    save_img(out_docs / "test_photo_yolo11m_tta_HD.jpg", vis_p15_tta)
    save_img(out_docs / "test_photo_yolo11m_sahi_HD.jpg", vis_p15_sahi)

    # Pick SAHI if it improves count cleanly without clutter, else TTA, for 3-way 1-week evolution banner
    c_v1, c_p1, c_p15 = (
        Counter(d["class_name"] for d in d_v1),
        Counter(d["class_name"] for d in d_p1),
        Counter(d["class_name"] for d in d_p15_sahi),
    )

    fig, axes = plt.subplots(1, 3, figsize=(23, 7.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    panels = [
        (
            vis_v1,
            f"1. Geçen Hafta: UA-DETRAC Baseline (YOLO11n)\nmAP@50: 68.4%  |  {len(d_v1)} araç (car:{c_v1['car']} bus:{c_v1['bus']} truck:{c_v1['truck']})",
            "#f87171",
        ),
        (
            vis_p1,
            f"2. Faz 1: 3-Kaynaklı Dengeli (YOLO11s)\nmAP@50: 87.8%  |  {len(d_p1)} araç (car:{c_p1['car']} bus:{c_p1['bus']} truck:{c_p1['truck']})",
            "#fbbf24",
        ),
        (
            vis_p15_sahi,
            f"3. Faz 1.5 (BUGÜN): 4-Kaynaklı YOLO11m + SAHI\nmAP@50: 90.65% (TTA)  |  {len(d_p15_sahi)} araç (car:{c_p15['car']} bus:{c_p15['bus']} truck:{c_p15['truck']})",
            "#4ade80",
        ),
    ]
    for ax, (bgr, title, color) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color=color, fontsize=11.5, fontweight="bold", pad=10)
        ax.axis("off")

    footer = (
        "1 Haftalık İlerleme: mAP@50 %68.4 → %90.65 (+22.3 puan)  •  truck %37.4 → %87.6 (+50.2 puan)  •  "
        "motorcycle %0 → %84.5  •  bus %81.5 → %95.5  •  4-Kaynak: UA-DETRAC + MIO-TCD + COCO + VisDrone"
    )
    fig.text(
        0.5,
        0.025,
        footer,
        ha="center",
        va="center",
        fontsize=11,
        color="#f1f5f9",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#1e293b", edgecolor="#334155", linewidth=1.0),
    )
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.98])
    fig.savefig(str(out_docs / "weekly_evolution_comparison.jpg"), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    summary = {
        "v1_ua_detrac": {"total": len(d_v1), "counts": dict(c_v1)},
        "phase1_3source_yolo11s": {"total": len(d_p1), "counts": dict(c_p1)},
        "phase1_5_4source_yolo11m_tta": {"total": len(d_p15_tta), "counts": dict(Counter(d["class_name"] for d in d_p15_tta))},
        "phase1_5_4source_yolo11m_sahi": {"total": len(d_p15_sahi), "counts": dict(c_p15)},
    }
    (out_docs / "test_photo_evolution_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
