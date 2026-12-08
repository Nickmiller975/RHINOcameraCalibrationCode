# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 15:26:33 2026

@author: jpmil
"""

# ============================================================
# 09_reconstruction_quality.py
# ============================================================
#
# PURPOSE:
# Calculate reprojection error.
#
# A reconstructed 3D point is projected back into each
# camera. We compare the predicted pixel location with
# the actual detected pixel location.
#
# ============================================================

import cv2
import numpy as np
import pandas as pd


# ------------------------------------------------------------
# FILES
# ------------------------------------------------------------

CALIBRATION_1 = "camera1_calibration.npz"
CALIBRATION_2 = "camera2_calibration.npz"

POSE_1 = "camera1_pose.npz"
POSE_2 = "camera2_pose.npz"

TRACKING_1 = "camera1_tracking.csv"
TRACKING_2 = "camera2_tracking.csv"

TRAJECTORY = "trajectory.csv"


# ------------------------------------------------------------
# LOAD CAMERA DATA
# ------------------------------------------------------------

cal1 = np.load(CALIBRATION_1)
cal2 = np.load(CALIBRATION_2)

K1 = cal1["K"]
D1 = cal1["distortion"]

K2 = cal2["K"]
D2 = cal2["distortion"]

pose1 = np.load(POSE_1)
pose2 = np.load(POSE_2)

R1 = pose1["R"]
t1 = pose1["t"]

R2 = pose2["R"]
t2 = pose2["t"]


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

tracking1 = pd.read_csv(TRACKING_1)
tracking2 = pd.read_csv(TRACKING_2)

trajectory = pd.read_csv(TRAJECTORY)


# ------------------------------------------------------------
# PROJECT 3D POINT INTO CAMERA
# ------------------------------------------------------------

def project_point(
    point,
    K,
    distortion,
    R,
    t
):

    point = np.asarray(
        point,
        dtype=np.float64
    ).reshape(1, 3)

    projected, _ = cv2.projectPoints(
        point,
        cv2.Rodrigues(R)[0],
        t,
        K,
        distortion
    )

    return projected.reshape(2)


# ------------------------------------------------------------
# CALCULATE ERRORS
# ------------------------------------------------------------

errors1 = []
errors2 = []

for _, trajectory_row in trajectory.iterrows():

    time = trajectory_row["time"]

    point_3D = np.array([
        trajectory_row["X"],
        trajectory_row["Y"],
        trajectory_row["Z"]
    ])

    # Find matching Camera 1 observation
    diff1 = np.abs(
        tracking1["time"] - time
    )

    index1 = diff1.idxmin()

    # Find matching Camera 2 observation
    diff2 = np.abs(
        tracking2["time"] - time
    )

    index2 = diff2.idxmin()

    actual1 = np.array([
        tracking1.loc[index1, "x"],
        tracking1.loc[index1, "y"]
    ])

    actual2 = np.array([
        tracking2.loc[index2, "x"],
        tracking2.loc[index2, "y"]
    ])

    predicted1 = project_point(
        point_3D,
        K1,
        D1,
        R1,
        t1
    )

    predicted2 = project_point(
        point_3D,
        K2,
        D2,
        R2,
        t2
    )

    error1 = np.linalg.norm(
        actual1 - predicted1
    )

    error2 = np.linalg.norm(
        actual2 - predicted2
    )

    errors1.append(error1)
    errors2.append(error2)


# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------

errors1 = np.array(errors1)
errors2 = np.array(errors2)

print()
print("==========================================")
print("RECONSTRUCTION QUALITY")
print("==========================================")

print()
print(
    "Camera 1 mean reprojection error:",
    np.mean(errors1),
    "pixels"
)

print(
    "Camera 2 mean reprojection error:",
    np.mean(errors2),
    "pixels"
)

print()
print(
    "Camera 1 maximum error:",
    np.max(errors1),
    "pixels"
)

print(
    "Camera 2 maximum error:",
    np.max(errors2),
    "pixels"
)