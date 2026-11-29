from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import circular_time_difference, score_prediction
from src.localization import locate_clock
from src.time_reading import (
    WORK_RADIUS,
    build_foreground_mask,
    compute_contrast_map,
    detect_hand_candidates,
    extract_clock_face,
    read_time,
    select_hour_and_minute_hands,
)
from tests.test_time_reading import make_synthetic_clock


def _draw_ray(
    image: np.ndarray,
    angle_deg: float,
    length_ratio: float,
    color_bgr: tuple[int, int, int],
    thickness: int = 3,
) -> None:
    center = image.shape[0] // 2
    rad = math.radians(angle_deg)
    end_x = int(round(center + center * length_ratio * math.sin(rad)))
    end_y = int(round(center - center * length_ratio * math.cos(rad)))
    cv2.line(image, (center, center), (end_x, end_y), color_bgr, thickness, cv2.LINE_AA)


def make_pipeline_figure(output_path: Path) -> None:
    circle = (250.0, 250.0, 180.0)
    img = make_synthetic_clock(
        "10:10",
        circle=circle,
        draw_ticks=True,
        draw_bezel=True,
        draw_counterweight=True,
        second_hand_angle_deg=210.0,
        second_hand_color=(20, 20, 225),
    )
    face = extract_clock_face(img, circle, work_radius=WORK_RADIUS)
    contrast = compute_contrast_map(face, work_radius=WORK_RADIUS)
    fg_mask = build_foreground_mask(face, work_radius=WORK_RADIUS, contrast_map=contrast)
    candidates = detect_hand_candidates(face, work_radius=WORK_RADIUS)
    selected = select_hour_and_minute_hands(candidates)

    overlay = face.copy()
    for cand in candidates:
        _draw_ray(overlay, cand.angle_deg, cand.tip_radius, (180, 180, 180), thickness=2)
    if selected is not None:
        hour_h, min_h = selected
        _draw_ray(overlay, hour_h.angle_deg, hour_h.tip_radius, (0, 200, 0), thickness=4)
        _draw_ray(overlay, min_h.angle_deg, min_h.tip_radius, (255, 140, 0), thickness=4)

    pred = read_time(img, circle)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), dpi=150)
    axes[0].imshow(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Normalized face")
    axes[1].imshow(contrast, cmap="magma")
    axes[1].set_title("2. CIELAB contrast")
    axes[2].imshow(fg_mask, cmap="gray")
    axes[2].set_title("3. Foreground mask")
    axes[3].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[3].set_title(f"4. Selected hands ({pred})")
    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def make_score_figure(output_path: Path) -> None:
    labels = [
        "Dev baseline\n(80 imgs)",
        "Dev improved\n(80 imgs)",
        "Held-out val\n(20 imgs)",
        "All train\n(100 imgs)",
    ]
    scores = [0.436, 0.605, 0.400, 0.564]
    colors = ["#7f8c8d", "#2e86ab", "#f18f01", "#2b9348"]

    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=150)
    bars = ax.bar(labels, scores, color=colors, width=0.55)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Accuracy with tolerance")
    ax.set_title("End-to-end Clock Reading Performance (with locate_clock)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def make_real_examples_figure(data_dir: Path, output_path: Path) -> None:
    train_csv = data_dir / "train.csv"
    img_dir = data_dir / "train" / "train"
    if not train_csv.is_file():
        return

    with train_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    successes = []
    failures = []
    for row in rows:
        img = cv2.imread(str(img_dir / row["ID"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        circle = locate_clock(img)
        if circle is None:
            continue
        pred = read_time(img, circle)
        pts = score_prediction(pred, row["time"])
        err = None if pred is None else circular_time_difference(pred, row["time"])
        if pts == 1.0 and len(successes) < 3:
            successes.append((row["ID"], row["time"], pred, err, img, circle))
        elif pts == 0.0 and pred is not None and len(failures) < 3:
            failures.append((row["ID"], row["time"], pred, err, img, circle))
        if len(successes) >= 3 and len(failures) >= 3:
            break

    samples = successes + failures
    if not samples:
        return

    cols = 3
    rows_n = math.ceil(len(samples) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(10.5, 3.6 * rows_n), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (img_id, truth, pred, err, img, circle) in zip(axes_flat, samples):
        face = extract_clock_face(img, circle, work_radius=WORK_RADIUS)
        cands = detect_hand_candidates(face, work_radius=WORK_RADIUS)
        sel = select_hour_and_minute_hands(cands)
        vis = face.copy()
        if sel is not None:
            _draw_ray(vis, sel[0].angle_deg, sel[0].tip_radius, (0, 220, 0), thickness=3)
            _draw_ray(vis, sel[1].angle_deg, sel[1].tip_radius, (255, 140, 0), thickness=3)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        tag = "OK" if err is not None and err <= 2 else f"err={err}m"
        ax.set_title(f"Truth {truth} | Pred {pred} ({tag})", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(samples) :]:
        ax.axis("off")

    fig.suptitle(
        "Sample Training Predictions (green = hour, blue/orange = minute)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "figures",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    make_pipeline_figure(args.output_dir / "geometry_and_pipeline.png")
    make_score_figure(args.output_dir / "score_progression.png")
    make_real_examples_figure(args.data_dir, args.output_dir / "real_examples.png")
    print(f"Saved presentation figures to {args.output_dir}")


if __name__ == "__main__":
    main()
