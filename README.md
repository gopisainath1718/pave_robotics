# Pave Robotics Take-Home: Crack Detection & Trajectory Planning

A computer-vision pipeline that detects cracks in pavement imagery captured by an OAK-D Pro stereo camera, extracts single-pixel-wide crack paths, and generates 3-D (x, y, z) waypoint trajectories for an XYZ cartesian gantry to seal each crack.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Architecture Overview](#architecture-overview)
- [Pipeline Stages](#pipeline-stages)
  - [1. Edge Detection](#1-edge-detection)
  - [2. Depth Alignment](#2-depth-alignment)
  - [3. Path Generation & Trajectory Planning](#3-path-generation--trajectory-planning)
- [Data Layout](#data-layout)
- [Installation](#installation)
- [Usage](#usage)
- [Coordinate System & Assumptions](#coordinate-system--assumptions)
- [Project Structure](#project-structure)

---

## Problem Statement

Pave's crack-sealing robot drives over asphalt, identifies cracks using an onboard stereo depth camera (OAK-D Pro, 1280x800 RGB + rectified depth), and then traces sealant over each crack with a gantry-mounted end effector. This repository implements the perception and planning stages of that pipeline:

1. **Detect** crack-like features in RGB imagery under varying lighting and road conditions.
2. **Align** the depth map to the RGB frame (if needed).
3. **Plan** ordered polyline trajectories with depth information so the gantry can follow each crack in 3-D space.

---

## Architecture Overview

```
RGB Image ──► Edge Detection ──► Skeletonization ──► Path Extraction ──► Trajectory
                  (binary mask)     (1-px curves)      (polylines)       (x, y, z)
                                                                            ▲
Depth Image ─── (optional alignment) ──────────────────────────────────────┘
```

The pipeline is split across three modules that can be run independently or composed programmatically:

| Module | Responsibility |
|---|---|
| `edge_detection.py` | RGB &rarr; binary crack mask |
| `depth_alignment.py` | Feature-based depth &harr; RGB registration (standalone utility) |
| `path_generation.py` | Mask &rarr; skeleton &rarr; polylines &rarr; 3-D trajectories |

---

## Pipeline Stages

### 1. Edge Detection

**Module:** `edge_detection.py`

Converts a raw pavement RGB image into a clean binary mask that highlights crack-like features. The pipeline handles uneven road illumination through adaptive thresholding.

**Steps:**

| Step | Technique | Parameters | Purpose |
|---|---|---|---|
| Grayscale | `cv2.cvtColor` | &mdash; | Reduce to single channel |
| Smoothing | Bilateral filter | d=9, &sigma;=75 | Suppress texture noise while preserving sharp crack edges |
| Thresholding | Adaptive Gaussian | blockSize=71, C=40 | Per-pixel threshold adapts to local illumination |
| Morphology | Closing (9&times;9 kernel) | &mdash; | Bridge small gaps in detected edges |

**Usage:**

```python
from edge_detection import process_image

img_bgr, binary_mask = process_image("data/RGB/sample_rgb_001.jpg")
# img_bgr:      (H, W, 3) uint8 BGR image
# binary_mask:  (H, W) uint8, values {0, 255}
```

### 2. Depth Alignment

**Module:** `depth_alignment.py`

An optional pre-processing step that warps the depth map into the RGB camera frame using feature-based registration. It was initially built to correct potential misalignment between the two modalities, but upon further inspection the depth maps provided by the OAK-D Pro turned out to already be well-registered to the RGB frame. As a result, this module is not called by the main pipeline (`path_generation.py`) and serves primarily as a standalone utility.

**Steps:**

1. Compute Canny edge maps on both the RGB and depth images to create a shared representation across modalities.
2. Detect ORB keypoints (up to 5000) on both edge maps.
3. Match descriptors with BFMatcher (Hamming distance) + Lowe's ratio test (threshold 0.75).
4. Estimate a homography via RANSAC (reprojection threshold 5.0 px).
5. Warp the depth image with `cv2.warpPerspective`.

Falls back gracefully (returns the original depth unchanged) if too few features or matches are found.

**Usage:**

```python
from depth_alignment import align_depth_to_rgb

aligned_depth, homography, n_matches = align_depth_to_rgb(rgb_img, depth_img)
# aligned_depth: (H, W) uint8 grayscale depth, warped to RGB frame
# homography:    (3, 3) float64 or None if fallback
# n_matches:     int, number of good descriptor matches used
```

### 3. Path Generation & Trajectory Planning

**Module:** `path_generation.py`

Takes the binary crack mask, reduces it to single-pixel-wide curves, extracts ordered polylines, and optionally samples a co-registered depth image to produce full 3-D waypoints.

#### Skeletonization

Iterative morphological thinning using a cross-shaped structuring element (9x9). The mask is repeatedly eroded, and the "lost" pixels at each iteration are accumulated into the skeleton until no foreground pixels remain.

#### Path Extraction

Contours are extracted from the skeleton with `cv2.findContours`. Three heuristic filters remove noise:

| Filter | Default | Rationale |
|---|---|---|
| `min_arc_length` | 20 px | Discard tiny fragments |
| `min_span` | 25 px | Bounding box must be spatially significant |
| `max_compactness` | 2.5 | `arc_length / bbox_diagonal` &mdash; real cracks are elongated (~1.0&ndash;1.5); closed noise loops score > 2.5 |

Paths are returned sorted longest-first so callers can prioritize.

#### Trajectory Generation

Each 2-D polyline is lifted to 3-D by sampling the depth image:

- **x** = column &minus; image_center_x (pixels, +x right)
- **y** = &minus;(row &minus; image_center_y) (pixels, +y up)
- **z** = depth value at that pixel (raw 8-bit depth units)

**Usage:**

```python
from path_generation import generate_paths, generate_trajectory

# 2-D polylines only
img_bgr, paths = generate_paths("data/RGB/sample_rgb_001.jpg")
# paths: list of (N, 2) int arrays in pixel coordinates

# Full 3-D trajectories
trajectories = generate_trajectory("data/RGB/sample_rgb_001.jpg")
# trajectories: list of (N, 3) float64 arrays with (x, y, z) waypoints
```

---

## Data Layout

The scripts expect image data alongside the source code:

```
pave_robotics_take_home/
├── data/
│   ├── RGB/
│   │   ├── <id>_rgb_<suffix>.jpg
│   │   └── ...
│   └── DEPTH/
│       ├── <id>_depth_vis_<suffix>.png
│       └── ...
├── edge_detection.py
├── path_generation.py
└── depth_alignment.py
```

RGB and depth filenames must follow the naming convention where `_rgb_` in the RGB filename maps to `_depth_vis_` in the depth filename, and `.jpg` maps to `.png`.

---

## Installation

### Prerequisites

- Python 3.10+
- A display server (X11/Wayland) for the interactive Matplotlib viewers

### Install Dependencies

```bash
pip install opencv-python numpy matplotlib
```

No `requirements.txt` is included in the repository. The full dependency list is:

| Package | Purpose |
|---|---|
| `opencv-python` | Image I/O, filtering, morphology, feature matching |
| `numpy` | Array operations |
| `matplotlib` | Interactive visualization |

---

## Usage

All scripts should be run from inside the `pave_robotics_take_home/` package directory so that relative imports and data paths resolve correctly:

```bash
cd pave_robotics_take_home
```

### Edge Detection Viewer

```bash
python edge_detection.py
```

Displays a side-by-side view of the original RGB image and its binary crack mask. Press **`n`** to advance to the next image.

### Depth Alignment Viewer

```bash
python depth_alignment.py          # start from first image
python depth_alignment.py 3        # start from image index 3
```

Shows three panels: RGB, original depth, and aligned depth. Prints match statistics to stdout.

### Path Generation & Trajectory Viewer

```bash
python path_generation.py          # start from first image
python path_generation.py 2        # start from image index 2
```

Displays three panels: RGB, skeleton, and detected paths overlaid on the original image. Trajectory waypoints (x, y, z) are printed to stdout for each detected crack.

### Programmatic Usage

```python
from edge_detection import process_image
from path_generation import generate_paths, generate_trajectory
from depth_alignment import align_depth_to_rgb

# Full pipeline
trajectories = generate_trajectory("data/RGB/sample_rgb_001.jpg")
for i, traj in enumerate(trajectories):
    print(f"Crack {i}: {len(traj)} waypoints, shape {traj.shape}")
```

---

## Coordinate System & Assumptions

- **Origin** is placed at the center of the image.
- **+x** points right, **+y** points up, **+z** is raw depth (higher value = further from camera).
- Coordinates are in **pixel units**; converting to metric distances requires camera intrinsics (focal length, pixel pitch) which are assumed known but not included here.
- The gantry is assumed to be positioned such that its XY plane is parallel to the road surface and the camera optical axis is roughly perpendicular to the pavement.
- Depth values are 8-bit visual depth (0&ndash;255) from the OAK-D stereo pipeline; mapping to metric depth requires the camera's depth scale factor.
- The depth map is assumed to be approximately co-registered with the RGB frame (as provided by the OAK-D rectification). The `depth_alignment.py` module can refine this alignment if needed, but `path_generation.py` does not call it automatically.

---

## Project Structure

```
pave_robotics_take_home/
├── README.md                          # This file
└── pave_robotics_take_home/
    ├── edge_detection.py              # Binary crack mask from RGB
    ├── path_generation.py             # Skeleton → polylines → 3-D trajectories
    ├── depth_alignment.py             # ORB-based depth-to-RGB registration
    ├── take home instructions.rtf     # Original problem statement
    └── data/
        ├── RGB/                       # Input RGB images (*.jpg)
        └── DEPTH/                     # Corresponding depth maps (*.png)
```

---

## References

- [Crack Detection on Highway or Pavement Using OpenCV](https://github.com/shomnathsomu/crack-detection-opencv/tree/master)
- [Extracting the outline of an image as a continuous path using OpenCV](https://stackoverflow.com/questions/69617169/extracting-the-outline-of-an-image-as-a-continuous-path-using-opencv)
- [Aligning RGB and Depth Images using OpenCV Python](https://stackoverflow.com/questions/77755141/aligning-rgb-and-depth-images-using-opencv-python)
- [OpenCV Documentation](https://docs.opencv.org/4.x/)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/contents.html)
- [OAK-D Pro — Luxonis](https://docs.luxonis.com/hardware/products/OAK-D%20Pro)
