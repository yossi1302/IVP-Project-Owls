"""Make presentation slides for the clock localization part.

Saves one PNG per slide plus slides.pdf in outputs/presentation/.
Numbers on the slides were measured on the 100 training images; update them
here if the method changes.

Usage: .venv/bin/python scripts/make_localization_slides.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))

import make_localization_figures as figures  # noqa: E402

out_dir = root / "outputs" / "presentation"
fig_dir = root / "outputs" / "report_figures"
SIZE = (13.33, 7.5)  # 16:9 in inches


def new_slide(title):
    fig = plt.figure(figsize=SIZE)
    fig.text(0.05, 0.92, title, fontsize=28, weight="bold", va="top")
    return fig


def bullets(fig, lines, x=0.06, y=0.78, size=18, gap=0.075):
    for line in lines:
        indent = line.startswith("  ")
        text = ("–  " if indent else "•  ") + line.strip()
        fig.text(x + (0.03 if indent else 0), y, text, fontsize=size - 2 * indent, va="top")
        y -= gap


def picture(fig, path, box):
    ax = fig.add_axes(box)
    ax.imshow(mpimg.imread(path))
    ax.axis("off")


def make_slides():
    slides = []

    fig = plt.figure(figsize=SIZE)
    fig.text(0.5, 0.58, "Finding the clock face", fontsize=40, weight="bold", ha="center")
    fig.text(0.5, 0.45, "Clock localization and preprocessing", fontsize=22, ha="center")
    fig.text(0.5, 0.35, "Sean Ermilov", fontsize=18, ha="center", color="0.3")
    slides.append(fig)

    fig = new_slide("What this step does")
    bullets(fig, [
        "Input: a photo (any size, 250 to 10000 px wide)",
        "Output: clock centre and radius in the original photo's pixels, or None",
        "Hand reading (Omer) works inside this circle",
        "Rules: no machine learning, no manual cropping,",
        "  the same procedure for every image",
        "Detection runs on a copy shrunk to 512 px, then we scale back up",
        "  checked: same answer to the pixel on all training images",
    ])
    slides.append(fig)

    fig = new_slide("Pipeline")
    picture(fig, fig_dir / "localization_pipeline.png", [0.02, 0.30, 0.96, 0.52])
    bullets(fig, [
        "Hough proposes up to 60 circles; most come from background texture",
        "Each candidate gets a radial edge score; the biggest circle among the best wins",
    ], y=0.24, size=16, gap=0.065)
    slides.append(fig)

    fig = new_slide("Radial edge score")
    bullets(fig, [
        "Check 360 points on each candidate circle",
        "A point counts if a nearby edge points along the radius",
        "  a clock rim does this all the way round, bark or gravel doesn't",
        "Subtract what a random circle would get on this image",
        "  otherwise busy images give every circle a high score",
        "Rim and inner dial rings score about the same:",
        "  take the largest circle within 80% of the best score",
    ])
    slides.append(fig)

    fig = new_slide("Fallback for weak rims")
    picture(fig, fig_dir / "localization_fallback.png", [0.37, 0.03, 0.61, 0.84])
    bullets(fig, [
        "Score below 0.45: try again",
        "Contrast-enhanced copy (CLAHE)",
        "Looser edge thresholds",
        "Keep the higher score",
        "Same rule for every image",
    ], x=0.03, y=0.75, size=15, gap=0.08)
    slides.append(fig)

    fig = new_slide("Results on the 100 training images")
    bullets(fig, [
        "Circle returned on 98 / 100",
        "About 92 / 100 on the clock face (judged by eye, no ground truth)",
        "End-to-end with Omer's hand reading: 54 / 100 times within 2 min",
        "  wrong circle: 7 images, only 1 of them read correctly",
        "  right circle: 91 images, 53 read correctly",
        "  so most remaining errors come after localization",
        "Preprocessing: 11 options tried (blur, colour channel, size)",
        "  none clearly better than gray + median blur",
    ])
    slides.append(fig)

    fig = new_slide("What works and what doesn't")
    picture(fig, fig_dir / "localization_examples.png", [0.02, 0.02, 0.96, 0.82])
    slides.append(fig)

    fig = new_slide("Limitations")
    bullets(fig, [
        "Assumes a round rim: square clocks and clocks without a rim fail",
        "Tilted clocks are ellipses, a circle only fits roughly",
        "Small changes (shrinking, padding) can flip the choice on hard images",
        "Low score means probably wrong, but a high score is no guarantee",
        "Parameters were set by looking at all 100 training images,",
        "  including the 20 used for validation",
    ])
    slides.append(fig)
    return slides


def main():
    figures.main()  # (re)make the figures the slides use
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = make_slides()
    with PdfPages(out_dir / "slides.pdf") as pdf:
        for number, fig in enumerate(slides, 1):
            fig.savefig(out_dir / f"slide_{number:02d}.png", dpi=100)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"{len(slides)} slides in {out_dir}")


if __name__ == "__main__":
    main()
