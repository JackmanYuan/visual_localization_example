# Visual Localization Pipeline

This repository demonstrates a simple visual localization pipeline based on COLMAP sparse reconstruction and Perspective-n-Point (PnP) relocalization.

The main idea is:

1. Run Structure-from-Motion (SfM) with COLMAP to reconstruct a sparse 3D map.
2. Extract 3D points and descriptors from the COLMAP output.
3. Match query image features to the reconstructed 3D map.
4. Estimate camera pose using PnP with RANSAC.
5. Visualize the sparse map, COLMAP cameras, and relocalized poses.

This project provides a compact and readable implementation of a classical visual localization pipeline.

---

## Installation

It is recommended to install dependencies using `requirements.txt`.

```bash
pip install -r requirements.txt
````

### requirements.txt

```
numpy
opencv-python
pycolmap
# pycolmap-cuda
plotly
open3d
```

Notes:

* `pycolmap` provides Python bindings for COLMAP.
* If you have a CUDA-enabled build of COLMAP, you may use `pycolmap-cuda` instead.

---

## Test Dataset

You can download example datasets from the official COLMAP dataset page:
[https://demuc.de/colmap/datasets/](https://demuc.de/colmap/datasets/)

---

## Usage

The repository is organized into two main notebook stages.

### Step 1: Run SfM reconstruction

First, run:

```text
run_sfm.ipynb
````

This notebook takes an image folder as input and runs COLMAP Structure-from-Motion to generate the sparse reconstruction.

After this step, you should obtain COLMAP outputs such as:

```text
images/
database.db
sparse/0/
```

These files are required for the localization stage.

### Step 2: Run query image relocalization

After SfM is completed, run:

```text
query_images_localization.ipynb
```

This notebook:

* loads the COLMAP sparse reconstruction
* builds the 3D point descriptor index from the COLMAP database
* runs PnP relocalization for query images
* visualizes the sparse map, COLMAP camera poses, and relocalized poses
* compares relocalization results against the SfM reconstruction

---

## Visualization

The visualization in `query_images_localization.ipynb` includes:

* COLMAP sparse map
* COLMAP camera poses
* relocalized query camera poses
* camera frustums
* trajectory overlays for comparison

Plotly is used for interactive 3D visualization.

---

## Export Sparse Map

After SfM reconstruction, the sparse map can also be exported to `.ply` for viewing in Open3D or other 3D tools.

```python
import open3d as o3d

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

o3d.io.write_point_cloud("colmap_sparse_map.ply", pcd)
```

---




