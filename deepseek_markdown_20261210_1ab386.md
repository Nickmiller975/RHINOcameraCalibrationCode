# Multi-Camera 3D Tracking Pipeline

Reconstructs the 3D trajectory of a tracked object from synchronised videos
filmed by two or more cameras. The object may be an ArUco marker or a
coloured region — selected in `config.py`.

## What this tool does

Given checkerboard photos, one reference photo per camera, and one
recording per camera, the pipeline runs six stages:

1. **Intrinsic calibration** — checkerboard photos → camera matrix and lens distortion.
2. **Environment pose** — one reference photo per camera + known ArUco marker
   positions → each camera's position and orientation in the room.
3. **Synchronisation** — tracks a shared ArUco marker across all recordings and
   correlates its motion to compute each camera's time offset.
4. **Object tracking** — tracks the chosen object (ArUco marker ID or colour)
   through each recording.
5. **Triangulation** — combines the tracked points from all cameras into 3D
   coordinates, using the pose and sync offset for each.
6. **Quality report** — reprojects the 3D points back into each camera and
   reports RMS reprojection error.

Everything is configurable in one file: `config.py`. No absolute paths are
hard-coded — the entire folder can be copied or moved freely.

---

## Requirements

- **Python 3.8 or newer**
- **OpenCV 4.7 or newer** — installed as `opencv-contrib-python`
  (not `opencv-python` — the ArUco functions are in the contrib package)
- `numpy`, `pandas`, `matplotlib`

Install everything with:

```bash
pip install -r requirements.txt