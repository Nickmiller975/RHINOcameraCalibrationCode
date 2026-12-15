# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 12:09:03 2026

@author: jpmil
"""
"""
config.py

============================================================================
USER CONFIGURATION FILE
============================================================================

This is the ONLY file a normal user needs to edit.

Everything else (folder creation, file naming, pipeline logic) is handled
automatically by `pipeline.py`.

------------------------------------------------------------------------
QUICKSTART
------------------------------------------------------------------------
1. Copy this folder onto your computer.
2. In a terminal:

       pip install -r requirements.txt
       python pipeline.py

   On first run, empty input folders are created with PLACE_FILES_HERE.txt
   hints so you know what to drop where.

3. Edit the settings below to match your experiment.

4. Run again. Results appear under outputs/.

------------------------------------------------------------------------
EXPECTED FOLDER LAYOUT (auto-created on first run)
------------------------------------------------------------------------

<this folder>/
├── config.py                          (this file)
├── pipeline.py                        (the main script)
├── requirements.txt
├── README.md
├── calibration_photos/
│   ├── camera_01/                     <- checkerboard photos for camera 1
│   ├── camera_02/
│   └── camera_03/
├── reference_photos/
│   ├── camera_01_reference.jpg
│   ├── camera_02_reference.jpg
│   └── camera_03_reference.jpg
├── recordings/
│   ├── camera_01_recording.mp4
│   ├── camera_02_recording.mp4
│   └── camera_03_recording.mp4
└── outputs/                           <- auto-created
"""

from pathlib import Path


# ============================================================================
# 1. PROJECT ROOT
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================================
# 2. CAMERAS
# ============================================================================

CAMERAS = {
    "Camera 01": {
        "calibration_photos_folder": PROJECT_ROOT / "calibration_photos" / "camera_01",
        "reference_photo":           PROJECT_ROOT / "reference_photos"   / "camera_01_reference.jpg",
        "recording":                 PROJECT_ROOT / "recordings"         / "camera_01_recording.mp4",
    },
    "Camera 02": {
        "calibration_photos_folder": PROJECT_ROOT / "calibration_photos" / "camera_02",
        "reference_photo":           PROJECT_ROOT / "reference_photos"   / "camera_02_reference.jpg",
        "recording":                 PROJECT_ROOT / "recordings"         / "camera_02_recording.mp4",
    },
    "Camera 03": {
        "calibration_photos_folder": PROJECT_ROOT / "calibration_photos" / "camera_03",
        "reference_photo":           PROJECT_ROOT / "reference_photos"   / "camera_03_reference.jpg",
        "recording":                 PROJECT_ROOT / "recordings"         / "camera_03_recording.mp4",
    },
}


# ============================================================================
# 3. STAGE TOGGLES
# ============================================================================

RUN_INTRINSIC_CALIBRATION = True
RUN_ENVIRONMENT_POSE      = True
RUN_SYNCHRONISATION       = True
RUN_OBJECT_TRACKING       = True
RUN_TRIANGULATION         = True
RUN_QUALITY_REPORT        = True


# ============================================================================
# 4. CHECKERBOARD (INTRINSIC CALIBRATION)
# ============================================================================

CHECKERBOARD_INTERNAL_CORNERS = (8, 6)
CHECKERBOARD_SQUARE_SIZE_M    = 0.024
MIN_INTRINSIC_CALIBRATION_IMAGES = 10
SHOW_CHECKERBOARD_DETECTIONS  = False
INTRINSIC_RMS_NOTE_THRESHOLD_PX    = 1.0
INTRINSIC_RMS_WARNING_THRESHOLD_PX = 5.0


# ============================================================================
# 5. ROOM
# ============================================================================

ROOM_DIMENSIONS_M = (3.34, 3.63, 2.52)


# ============================================================================
# 6. ARUCO MARKERS (WORLD GEOMETRY)
# ============================================================================
# These markers are physically fixed to walls/floors at measured positions.
# They are used to compute each camera's pose in room coordinates, and the
# synchronisation marker can also be one of them.

ARUCO_DICTIONARY_NAME = "DICT_4X4_50"
ARUCO_MARKER_SIZE_M   = 0.10

ARUCO_RANSAC_ITERATIONS        = 300
ARUCO_RANSAC_REPROJECTION_PX   = 5.0
ARUCO_RANSAC_CONFIDENCE        = 0.99
ARUCO_MIN_INLIER_CORNERS       = 6
ARUCO_MIN_INLIER_MARKERS       = 2

MARKERS = {
    0:  {"centre": (2.00, 3.62, 2.00), "plane": "XZ", "direction": -1, "corner_shift": 0},
    1:  {"centre": (0.00, 2.62, 1.60), "plane": "YZ", "direction": -1, "corner_shift": 0},
    2:  {"centre": (0.00, 2.62, 1.00), "plane": "YZ", "direction": -1, "corner_shift": 0},
    6:  {"centre": (3.34, 2.62, 1.00), "plane": "YZ", "direction":  1, "corner_shift": 0},
    10: {"centre": (2.00, 3.62, 1.00), "plane": "XZ", "direction": -1, "corner_shift": 0},
}


# ============================================================================
# 7. COLOURED REFERENCE BOXES (OPTIONAL POSE REFINEMENT)
# ============================================================================

USE_COLOURED_BOXES = True
BOXES = {}


# ============================================================================
# 8. COLOUR RANGES (HSV)
# ============================================================================
# Used both by the optional coloured-box pose refinement and by
# TRACKING_METHOD = "colour" (see section 10).

COLOUR_RANGES = {
    "red": [
        ((0,   100,  60), (10,  255, 255)),
        ((170, 100,  60), (179, 255, 255)),
    ],
    "orange": [((5,   100,  60), (25,  255, 255))],
    "green":  [((35,   70,  50), (90,  255, 255))],
    "blue":   [((90,   70,  50), (135, 255, 255))],
    "yellow": [((20,   80,  70), (38,  255, 255))],
}

MIN_BOX_CONTOUR_AREA_PX       = 500
COLOUR_MASK_KERNEL_SIZE       = 5
MAX_BOX_MATCH_DISTANCE_PX     = 300
DRAW_PROJECTED_BOX_GEOMETRY   = True

BOX_CORNER_ROI_PADDING_PX     = 18
BOX_CORNER_MAX_FEATURES       = 120
BOX_CORNER_QUALITY_LEVEL      = 0.01
BOX_CORNER_MIN_DISTANCE_PX    = 5
BOX_CORNER_SEARCH_RADIUS_PX   = 40
BOX_CORNER_EDGE_LOW_THRESHOLD = 35
BOX_CORNER_EDGE_HIGH_THRESHOLD= 110
MIN_BOX_CORNERS_FOR_REFINEMENT= 1


# ============================================================================
# 9. SYNCHRONISATION
# ============================================================================
# A single ArUco marker that is visible in every camera's recording is used
# to find the time offset between cameras (via motion correlation).
# This marker does NOT have to be the object we are tracking — it can be a
# marker on a wall that simply moves during the recording, or a marker
# physically attached to the object.

SYNCHRONISATION_MARKER_ID        = 11
SYNCHRONISATION_MAX_OFFSET_S     = 2.0
SYNCHRONISATION_OFFSET_STEP_S    = 0.005
SYNCHRONISATION_MIN_OVERLAP      = 60
SYNCHRONISATION_MAX_SAMPLE_GAP_S = 0.10
SYNCHRONISATION_MAX_MISSING_FRAMES = 5
SYNCHRONISATION_SHOW_PLOTS       = True


# ============================================================================
# 10. OBJECT TRACKING
# ============================================================================
# What we want to reconstruct in 3D. Choose a method:

TRACKING_METHOD = "aruco"     # one of: "aruco", "colour"

# --- If TRACKING_METHOD = "aruco" ------------------------------------------
# The ID of the ArUco marker you want to track through the recordings.
# Note: this can be the same as SYNCHRONISATION_MARKER_ID or different.

OBJECT_ARUCO_MARKER_ID = 11

# --- If TRACKING_METHOD = "colour" -----------------------------------------
# The colour name from COLOUR_RANGES that describes the object.
# The tracker returns the centroid of the largest matching blob in each frame.

OBJECT_COLOUR_NAME       = "yellow"
OBJECT_MIN_CONTOUR_AREA_PX = 100

# --- Common tracking settings ---------------------------------------------
# Reject observations where the tracker jumps by more than this many pixels
# between consecutive frames (helps against mis-detections).
MAX_FRAME_TO_FRAME_JUMP_PX = 500


# ============================================================================
# 11. TRIANGULATION / QUALITY
# ============================================================================

MAX_TIME_MATCH_DIFFERENCE_S  = 0.015
POSE_RMS_NOTE_THRESHOLD_PX    = 2.0
POSE_RMS_WARNING_THRESHOLD_PX = 5.0
CAMERA_AXIS_LENGTH_M          = 0.25