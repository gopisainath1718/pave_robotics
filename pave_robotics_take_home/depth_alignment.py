"""
Feature-based depth-to-RGB alignment using ORB keypoints on Canny edge maps.

Usage:
    python depth_alignment.py          # visualise all pairs
    python depth_alignment.py <index>  # visualise a single pair (0-based)
"""

import os
import sys
import glob
import numpy as np
import cv2
from matplotlib import pyplot as plt

_dir = os.path.dirname(os.path.abspath(__file__))


def rgb_path_to_depth_path(rgb_path: str) -> str:
    """Derive the matching depth image path from an RGB image path."""
    basename = os.path.basename(rgb_path)
    depth_name = basename.replace('_rgb_', '_depth_vis_').replace('.jpg', '.png')
    return os.path.join(_dir, 'data', 'DEPTH', depth_name)


def align_depth_to_rgb(rgb_img: np.ndarray, depth_img: np.ndarray,
                       n_features: int = 5000,
                       ratio_thresh: float = 0.75) -> tuple[np.ndarray, np.ndarray | None, int]:
    """
    Align a depth image to its corresponding RGB image using ORB features
    detected on Canny edge maps of both modalities.

    Returns
    -------
    aligned_depth : np.ndarray   – the warped depth image
    H             : np.ndarray | None – the 3x3 homography (None if fallback)
    n_matches     : int          – number of good feature matches used
    """
    h, w = rgb_img.shape[:2]

    # --- 1. Build edge maps so both modalities share a common representation ---
    gray_rgb = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)
    if len(depth_img.shape) == 3:
        gray_depth = cv2.cvtColor(depth_img, cv2.COLOR_BGR2GRAY)
    else:
        gray_depth = depth_img

    # resize depth if dimensions differ
    if gray_depth.shape[:2] != (h, w):
        gray_depth = cv2.resize(gray_depth, (w, h))

    edges_rgb = cv2.Canny(gray_rgb, 50, 150)
    edges_depth = cv2.Canny(gray_depth, 50, 150)

    # --- 2. Detect ORB keypoints & descriptors on edges ---
    orb = cv2.ORB_create(nfeatures=n_features)
    kp_rgb, des_rgb = orb.detectAndCompute(edges_rgb, None)
    kp_depth, des_depth = orb.detectAndCompute(edges_depth, None)

    if des_rgb is None or des_depth is None or len(kp_rgb) < 4 or len(kp_depth) < 4:
        print("  [warn] not enough features – returning depth unchanged")
        return gray_depth, None, 0

    # --- 3. Match descriptors (BFMatcher + ratio test) ---
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des_depth, des_rgb, k=2)

    good = []
    for m, n in raw_matches:
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    n_matches = len(good)
    if n_matches < 4:
        print(f"  [warn] only {n_matches} good matches – returning depth unchanged")
        return gray_depth, None, n_matches

    # --- 4. Compute homography (RANSAC) ---
    pts_depth = np.float32([kp_depth[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_rgb = np.float32([kp_rgb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_depth, pts_rgb, cv2.RANSAC, 5.0)
    if H is None:
        print("  [warn] homography estimation failed – returning depth unchanged")
        return gray_depth, None, n_matches

    # --- 5. Warp depth image ---
    aligned = cv2.warpPerspective(gray_depth, H, (w, h))
    inliers = int(mask.sum()) if mask is not None else n_matches
    print(f"  aligned with {inliers}/{n_matches} inliers")

    return aligned, H, n_matches


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    image_paths = sorted(glob.glob(os.path.join(_dir, 'data/RGB/*.jpg')))
    if not image_paths:
        print("No RGB images found in data/RGB/")
        sys.exit(1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    idx = [0]

    if len(sys.argv) > 1:
        idx[0] = int(sys.argv[1]) % len(image_paths)

    def show(i):
        rgb_path = image_paths[i]
        depth_path = rgb_path_to_depth_path(rgb_path)
        rgb_img = cv2.imread(rgb_path)
        depth_img = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)

        if depth_img is None:
            print(f"Depth image not found: {depth_path}")
            return

        print(f"\n[{i+1}/{len(image_paths)}] {os.path.basename(rgb_path)}")
        aligned, H, n = align_depth_to_rgb(rgb_img, depth_img)

        for ax in axes:
            ax.cla()

        axes[0].imshow(cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB))
        axes[0].set_title('RGB')

        axes[1].imshow(depth_img, cmap='inferno')
        axes[1].set_title('Depth (original)')

        axes[2].imshow(aligned, cmap='inferno')
        axes[2].set_title(f'Depth (aligned, {n} matches)')

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(f'Image {i+1}/{len(image_paths)}  |  press "n" for next')
        fig.canvas.draw()

    def on_key(event):
        if event.key == 'n':
            idx[0] = (idx[0] + 1) % len(image_paths)
            show(idx[0])

    fig.canvas.mpl_connect('key_press_event', on_key)
    show(idx[0])
    plt.tight_layout()
    plt.show()