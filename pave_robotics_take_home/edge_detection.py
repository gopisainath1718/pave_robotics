"""
Edge detection for pavement crack images.

Applies bilateral filtering, adaptive thresholding, and morphological
closing to produce a binary mask highlighting crack-like features.

Usage:
    python edge_detection.py          # visualise all images (press 'n' for next)
    python edge_detection.py <index>  # visualise a single image (0-based)
"""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np
from matplotlib import pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
image_paths: list[str] = sorted(
    glob.glob(os.path.join(_SCRIPT_DIR, "data", "RGB", "*.jpg"))
)


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------
def process_image(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read an RGB image and produce a binary crack-edge mask.

    Pipeline
    --------
    1. Convert to grayscale.
    2. Bilateral filter (smooths noise while preserving edges).
    3. Adaptive Gaussian threshold (handles uneven illumination).
    4. Morphological closing (bridges small gaps in detected edges).

    Parameters
    ----------
    path : str
        Filesystem path to a BGR image readable by OpenCV.

    Returns
    -------
    img : np.ndarray
        Original BGR image (H x W x 3, uint8).
    mask : np.ndarray
        Binary edge mask (H x W, uint8, values 0 or 255).

    Raises
    ------
    FileNotFoundError
        If *path* does not exist or OpenCV cannot decode it.
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Bilateral filter — diameter 9, sigma_color/sigma_space 75.
    smoothed = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # Adaptive threshold: per-pixel threshold = weighted mean of a 71x71
    # neighbourhood minus constant C=40.  Handles uneven pavement lighting.
    thresh = cv2.adaptiveThreshold(
        smoothed,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY_INV,
        blockSize=71,
        C=40,
    )

    # Morphological closing (9x9 kernel) to bridge small gaps.
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    return img, mask


# ---------------------------------------------------------------------------
# Interactive visualisation
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not image_paths:
        print("No RGB images found in data/RGB/")
        raise SystemExit(1)

    fig, axes = plt.subplots(1, 2)
    idx = [0]

    def show(i: int) -> None:
        path = image_paths[i]
        img, mask = process_image(path)

        for ax in axes:
            ax.cla()

        axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0].set_title(os.path.basename(path))
        axes[1].imshow(mask, cmap="gray")
        axes[1].set_title("Edge Mask")

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(
            f"Image {i + 1}/{len(image_paths)}  |  press 'n' for next"
        )
        fig.canvas.draw()

    def on_key(event) -> None:
        if event.key == "n":
            idx[0] = (idx[0] + 1) % len(image_paths)
            show(idx[0])

    fig.canvas.mpl_connect("key_press_event", on_key)
    show(0)
    plt.show()
