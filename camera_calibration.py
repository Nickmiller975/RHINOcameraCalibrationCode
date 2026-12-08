# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 15:19:42 2026

@author: jpmil
"""

# ============================================================
# 01_camera_calibration.py
# ============================================================
#
# PURPOSE:
# Calibrate one camera using checkerboard photographs.
#
# OUTPUT:
# - Camera matrix K
# - Lens distortion coefficients
# - Image resolution
# - Calibration error
#
# BEFORE RUNNING:
# Put calibration photographs into:
#
# calibration_images/
#
# Example:
# calibration_images/
#     image01.jpg
#     image02.jpg
#     image03.jpg
#     ...
#
# ============================================================

import cv2
import numpy as np
import glob

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

# Number of INTERNAL checkerboard corners.
#
# Example:
# A checkerboard with 10 x 7 squares has
# 9 x 6 internal corners.
#
CHECKERBOARD = (9, 6)

# Physical size of one checkerboard square in metres.
#
# Change this if your printed checkerboard uses a
# different square size.
#
SQUARE_SIZE = 0.025   # 25 mm

# Folder containing calibration photographs
IMAGE_FOLDER = "calibration_images"

# Name of output file
OUTPUT_FILE = "camera_calibration.npz"


# ------------------------------------------------------------
# CREATE THE 3D COORDINATES OF THE CHECKERBOARD
# ------------------------------------------------------------

# These are the known physical coordinates of the
# checkerboard corners.
#
# The checkerboard is assumed to lie in the Z = 0 plane.

object_points_single = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

object_points_single[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

object_points_single *= SQUARE_SIZE


# ------------------------------------------------------------
# ARRAYS TO STORE ALL CALIBRATION POINTS
# ------------------------------------------------------------

object_points = []
image_points = []

image_size = None

# ------------------------------------------------------------
# FIND ALL CALIBRATION IMAGES
# ------------------------------------------------------------

image_files = glob.glob(IMAGE_FOLDER + "/*.jpg")
image_files += glob.glob(IMAGE_FOLDER + "/*.jpeg")
image_files += glob.glob(IMAGE_FOLDER + "/*.png")

print("Found", len(image_files), "calibration images.")


# ------------------------------------------------------------
# PROCESS EACH IMAGE
# ------------------------------------------------------------

for filename in image_files:

    print("Processing:", filename)

    image = cv2.imread(filename)

    if image is None:
        print("Could not read:", filename)
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image_size = gray.shape[::-1]

    # Find checkerboard corners
    success, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        None
    )

    if success:

        # Improve corner accuracy
        corners_refined = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (
                cv2.TERM_CRITERIA_EPS +
                cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001
            )
        )

        object_points.append(object_points_single)
        image_points.append(corners_refined)

        # Draw detected corners so we can see them
        cv2.drawChessboardCorners(
            image,
            CHECKERBOARD,
            corners_refined,
            success
        )

        cv2.imshow("Checkerboard detection", image)
        cv2.waitKey(200)

        print("  Checkerboard detected.")

    else:
        print("  Checkerboard NOT detected.")


cv2.destroyAllWindows()


# ------------------------------------------------------------
# CHECK THAT WE FOUND ENOUGH IMAGES
# ------------------------------------------------------------

if len(object_points) < 10:
    raise RuntimeError(
        "Too few successful checkerboard detections. "
        "Take more calibration photographs."
    )


# ------------------------------------------------------------
# PERFORM CAMERA CALIBRATION
# ------------------------------------------------------------

print()
print("Calibrating camera...")

ret, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
    object_points,
    image_points,
    image_size,
    None,
    None
)


# ------------------------------------------------------------
# CALCULATE REPROJECTION ERROR
# ------------------------------------------------------------

total_error = 0

for i in range(len(object_points)):

    projected_points, _ = cv2.projectPoints(
        object_points[i],
        rvecs[i],
        tvecs[i],
        K,
        distortion
    )

    error = cv2.norm(
        image_points[i],
        projected_points,
        cv2.NORM_L2
    ) / len(projected_points)

    total_error += error

mean_error = total_error / len(object_points)


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

print()
print("==========================================")
print("CAMERA CALIBRATION RESULTS")
print("==========================================")

print()
print("Camera matrix:")
print(K)

print()
print("Distortion coefficients:")
print(distortion.ravel())

print()
print("Image resolution:")
print(image_size)

print()
print("Mean reprojection error:")
print(mean_error, "pixels")


# ------------------------------------------------------------
# SAVE CALIBRATION
# ------------------------------------------------------------

np.savez(
    OUTPUT_FILE,
    K=K,
    distortion=distortion,
    image_width=image_size[0],
    image_height=image_size[1]
)

print()
print("Calibration saved to:")
print(OUTPUT_FILE)