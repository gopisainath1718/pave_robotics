"""
Generate continuous paths and 3-D trajectories from detected pavement cracks.

Reads RGB images, runs the edge-detection pipeline from ``edge_detection.py``,
skeletonizes the binary mask to single-pixel-wide curves, then extracts
ordered polyline paths.  Optionally samples a co-registered depth image to
produce (x, y, z) robot-arm trajectories.

Usage:
    python path_generation.py          # visualise all images (press 'n' for next)
    python path_generation.py <index>  # visualise a single image (0-based)
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
from matplotlib import pyplot as plt

from edge_detection import image_paths, process_image


# ---------------------------------------------------------------------------
# Skeletonization
# ---------------------------------------------------------------------------
def skeletonize(binary: np.ndarray) -> np.ndarray:
    """Reduce a binary mask to single-pixel-wide curves via morphological thinning.

    Parameters
    ----------
    binary : np.ndarray
        Binary image (uint8, values 0 or 255).

    Returns
    -------
    np.ndarray
        Skeletonised binary image (same dtype/shape as *binary*).
    """
    skeleton = np.zeros_like(binary)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (9,9))
    remaining = binary.copy()

    while True:
        eroded = cv2.erode(remaining, element)
        dilated = cv2.dilate(eroded, element)
        diff = cv2.subtract(remaining, dilated)
        skeleton = cv2.bitwise_or(skeleton, diff)
        remaining = eroded.copy()
        if cv2.countNonZero(remaining) == 0:
            break

    return skeleton


# ---------------------------------------------------------------------------
# Path extraction
# ---------------------------------------------------------------------------
def extract_paths(
    skeleton: np.ndarray,
    min_arc_length: float = 20.0,
    min_span: int = 15,
) -> list[np.ndarray]:
    """Extract ordered continuous paths from a skeletonised binary image.

    Two heuristic filters discard false contours (noise blobs, tiny loops):

    * **min_arc_length** — minimum curve length in pixels.
    * **min_span** — minimum extent of the longer bounding-box side (pixels).

    Parameters
    ----------
    skeleton : np.ndarray
        Single-pixel-wide binary image (output of :func:`skeletonize`).
    min_arc_length : float
        Discard contours shorter than this (pixels).
    min_span : int
        Discard contours whose bounding box is smaller than this (pixels).

    Returns
    -------
    list[np.ndarray]
        Ordered polyline paths as (N, 2) int arrays of (x, y) pixel
        coordinates, sorted longest-first.
    """
    contours, _ = cv2.findContours(
        skeleton, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    paths: list[np.ndarray] = []
    for cnt in contours:
        pts = cnt.squeeze(axis=1)  # (N, 1, 2) → (N, 2)
        if len(pts) < 4:
            continue

        arc = cv2.arcLength(cnt, closed=False)
        if arc < min_arc_length:
            continue

        # Bounding-box span — longest side must be meaningful.
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        span = max(x_max - x_min, y_max - y_min)
        if span < min_span:
            continue

        paths.append(pts)

    # Sort longest first so callers can easily prioritise.
    paths.sort(key=len, reverse=True)
    return paths


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------
def generate_paths(
    image_path: str,
    min_arc_length: float = 20.0,
    min_span: int = 25,
    # max_compactness: float = 2.5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Run the full pipeline: image file → (original_image, polyline_paths).

    Parameters
    ----------
    image_path : str
        Path to an RGB image.
    min_arc_length, min_span
        Forwarded to :func:`extract_paths`.

    Returns
    -------
    img : np.ndarray
        Original BGR image.
    paths : list[np.ndarray]
        Polyline paths as (N, 2) int arrays in pixel coordinates.

    Raises
    ------
    FileNotFoundError
        If the image cannot be read.
    """
    img, edge_mask = process_image(image_path)
    skeleton = skeletonize(edge_mask)
    paths = extract_paths(
        skeleton,
        min_arc_length=min_arc_length,
        min_span=min_span,
    )
    return img, paths


# ---------------------------------------------------------------------------
# Depth-aware trajectory generation
# ---------------------------------------------------------------------------
def _rgb_path_to_depth_path(rgb_path: str) -> str:
    """Derive the matching depth-image path from an RGB image path.

    Assumes the directory layout::

        data/
        ├── RGB/   <image_id>_rgb_<suffix>.jpg
        └── DEPTH/ <image_id>_depth_vis_<suffix>.png
    """
    parent = os.path.dirname(os.path.dirname(rgb_path))
    depth_dir = os.path.join(parent, "DEPTH")
    basename = os.path.basename(rgb_path)
    depth_name = basename.replace("_rgb_", "_depth_vis_").replace(".jpg", ".png")
    return os.path.join(depth_dir, depth_name)


def generate_trajectory(image_path: str, **kwargs) -> list[np.ndarray]:
    """Generate robot-arm trajectories with depth as the z coordinate.

    Pixel coordinates are re-centred so the image centre is (0, 0),
    +x points right, and +y points up.  The z value at each waypoint is
    sampled from the co-registered depth image.

    Parameters
    ----------
    image_path : str
        Path to an RGB image.
    **kwargs
        Forwarded to :func:`generate_paths`.

    Returns
    -------
    list[np.ndarray]
        Each element is an (N, 3) float64 array of (x, y, z) waypoints.

    Raises
    ------
    FileNotFoundError
        If the depth image cannot be found.
    """
    img, paths = generate_paths(image_path, **kwargs)
    if not paths:
        return []

    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    # Load the aligned depth image.
    depth_path = _rgb_path_to_depth_path(image_path)
    depth_img = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
    if depth_img is None:
        raise FileNotFoundError(f"Depth image not found: {depth_path}")

    # Resize depth to match RGB dimensions if they differ.
    if depth_img.shape[:2] != (h, w):
        depth_img = cv2.resize(depth_img, (w, h))

    depth = depth_img.astype(np.float64)

    trajectories: list[np.ndarray] = []
    for pts in paths:
        traj = np.empty((len(pts), 3), dtype=np.float64)
        traj[:, 0] = pts[:, 0] - cx              # x: centre-origin
        traj[:, 1] = -(pts[:, 1] - cy)           # y: centre-origin, +y up
        traj[:, 2] = depth[pts[:, 1], pts[:, 0]]  # z: depth at each (row, col)
        trajectories.append(traj)

    return trajectories


# ---------------------------------------------------------------------------
# Interactive visualisation
# ---------------------------------------------------------------------------
def _print_trajectories(
    index: int, basename: str, trajectories: list[np.ndarray]
) -> None:
    """Pretty-print trajectory waypoints to stdout."""
    print(f"\n[{index + 1}/{len(image_paths)}] {basename}")
    print(f"  {len(trajectories)} trajectory(s)")
    for j, traj in enumerate(trajectories):
        print(f"\n  --- Trajectory {j} ({len(traj)} waypoints) ---")
        print(f'  {"Step":>4s}  {"X":>8s}  {"Y":>8s}  {"Z":>8s}')
        for step, (x, y, z) in enumerate(traj):
            print(f"  {step:4d}  {x:8.1f}  {y:8.1f}  {z:8.1f}")


if __name__ == "__main__":
    if not image_paths:
        print("No RGB images found in data/RGB/")
        sys.exit(1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    idx = [0]

    if len(sys.argv) > 1:
        idx[0] = int(sys.argv[1]) % len(image_paths)

    # Fixed RNG seed for reproducible per-path colours.
    rng = np.random.default_rng(42)

    def show(i: int) -> None:
        path = image_paths[i]
        img, paths = generate_paths(path)
        trajectories = generate_trajectory(path)

        _print_trajectories(i, os.path.basename(path), trajectories)

        # Re-run edge detection to obtain the skeleton for display.
        _, edge_mask = process_image(path)
        skeleton = skeletonize(edge_mask)

        for ax in axes:
            ax.cla()

        # Panel 1 — original RGB image.
        axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0].set_title("RGB")

        # Panel 2 — skeleton.
        axes[1].imshow(skeleton, cmap="gray")
        axes[1].set_title("Skeleton")

        # Panel 3 — detected paths overlaid on the image.
        overlay = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
        colours = rng.integers(80, 255, size=(len(paths), 3))
        for j, p in enumerate(paths):
            colour = tuple(int(c) for c in colours[j])
            cv2.polylines(overlay, [p], isClosed=False, color=colour, thickness=2)

        axes[2].imshow(overlay)
        axes[2].set_title(f"{len(trajectories)} trajectories")

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(
            f"Image {i + 1}/{len(image_paths)}  |  press 'n' for next"
            f"  |  {os.path.basename(path)}"
        )
        fig.canvas.draw()

    def on_key(event) -> None:
        if event.key == "n":
            idx[0] = (idx[0] + 1) % len(image_paths)
            show(idx[0])

    fig.canvas.mpl_connect("key_press_event", on_key)
    show(idx[0])
    plt.tight_layout()
    plt.show()
