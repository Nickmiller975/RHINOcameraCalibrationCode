# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 15:20:20 2026

@author: jpmil
"""

# ============================================================
# 02_camera_pose.py
# ============================================================
#
# PURPOSE:
# Determine camera position and orientation using fixed
# ArUco reference markers.
#
# INPUT:
# - Camera calibration file
# - Image showing the reference markers
# - Known 3D positions of the markers
#
# OUTPUT:
# - Rotation matrix R
# - Translation vector t
# - Camera position C
#
# ============================================================

import cv2
import numpy as np


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

CALIBRATION_FILE = "camera_calibration.npz"

REFERENCE_IMAGE = "reference_image.jpg"

OUTPUT_FILE = "camera_pose.npz"

# ArUco dictionary
ARUCO_DICTIONARY = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

DETECTOR_PARAMETERS = cv2.aruco.DetectorParameters()

DETECTOR = cv2.aruco.ArucoDetector(
    ARUCO_DICTIONARY,
    DETECTOR_PARAMETERS
)

# Physical size of each marker in metres
MARKER_SIZE = 0.10


# ------------------------------------------------------------
# DEFINE MARKER POSITIONS
# ------------------------------------------------------------
#
# These are the CENTRES of the markers in your global
# coordinate system.
#
# YOU MUST CHANGE THESE VALUES to match your real setup.
#
# Example:
#
# Marker 0 is at (0, 0, 0)
# Marker 1 is at (2, 0, 0)
# Marker 2 is at (0, 2, 0)
# Marker 3 is at (2, 2, 0)
#
# Units = metres.
#

MARKER_POSITIONS = {

    0: np.array([0.0, 0.0, 0.0]),
    1: np.array([2.0, 0.0, 0.0]),
    2: np.array([0.0, 2.0, 0.0]),
    3: np.array([2.0, 2.0, 0.0])

}


# ------------------------------------------------------------
# LOAD CAMERA CALIBRATION
# ------------------------------------------------------------

calibration = np.load(CALIBRATION_FILE)

K = calibration["K"]
distortion = calibration["distortion"]


# ------------------------------------------------------------
# LOAD REFERENCE IMAGE
# ------------------------------------------------------------

image = cv2.imread(REFERENCE_IMAGE)

if image is None:
    raise RuntimeError(
        "Could not load reference image."
    )


# ------------------------------------------------------------
# DETECT ARUCO MARKERS
# ------------------------------------------------------------

corners, ids, rejected = DETECTOR.detectMarkers(image)

if ids is None:
    raise RuntimeError(
        "No ArUco markers were detected."
    )


print("Detected marker IDs:")
print(ids.ravel())


# ------------------------------------------------------------
# BUILD 3D AND 2D POINT LISTS
# ------------------------------------------------------------

object_points = []
image_points = []


for marker_corners, marker_id_array in zip(corners, ids):

    marker_id = int(marker_id_array[0])

    if marker_id not in MARKER_POSITIONS:
        continue

    centre = MARKER_POSITIONS[marker_id]

    half = MARKER_SIZE / 2

    # 3D coordinates of the four marker corners
    marker_3D = np.array([
        [centre[0] - half, centre[1] - half, centre[2]],
        [centre[0] + half, centre[1] - half, centre[2]],
        [centre[0] + half, centre[1] + half, centre[2]],
        [centre[0] - half, centre[1] + half, centre[2]]
    ], dtype=np.float32)

    marker_2D = marker_corners[0].astype(np.float32)

    object_points.extend(marker_3D)
    image_points.extend(marker_2D)


object_points = np.array(object_points, dtype=np.float32)
image_points = np.array(image_points, dtype=np.float32)


if len(object_points) < 4:
    raise RuntimeError(
        "Not enough known marker points were detected."
    )


# ------------------------------------------------------------
# SOLVE CAMERA POSE
# ------------------------------------------------------------

success, rvec, tvec = cv2.solvePnP(
    object_points,
    image_points,
    K,
    distortion,
    flags=cv2.SOLVEPNP_ITERATIVE
)

if not success:
    raise RuntimeError(
        "Camera pose could not be calculated."
    )


# Convert rotation vector into rotation matrix
R, _ = cv2.Rodrigues(rvec)


# ------------------------------------------------------------
# CALCULATE CAMERA CENTRE
# ------------------------------------------------------------
#
# OpenCV gives:
#
# X_camera = R X_world + t
#
# Therefore:
#
# C = -R^T t
#

camera_position = -R.T @ tvec


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

print()
print("==========================================")
print("CAMERA POSE")
print("==========================================")

print()
print("Rotation matrix:")
print(R)

print()
print("Translation:")
print(tvec)

print()
print("Camera position:")
print(camera_position.ravel(), "metres")


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

np.savez(
    OUTPUT_FILE,
    R=R,
    t=tvec,
    camera_position=camera_position
)

print()
print("Camera pose saved to:")
print(OUTPUT_FILE)