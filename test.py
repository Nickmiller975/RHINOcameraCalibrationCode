# -*- coding: utf-8 -*-
"""
06_object_tracking.py

Tracks a yellow object in TWO camera videos.

INPUT:
    camera1.mp4
    camera2.mp4

OUTPUT:
    camera1_tracking.csv
    camera2_tracking.csv

Also produces two separate trajectory plots.
"""

# ============================================================
# IMPORTS
# ============================================================

import cv2
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

VIDEO_FILES = [
    "camera1.mp4",
    "camera2.mp4"
]

OUTPUT_FILES = [
    "camera1_tracking.csv",
    "camera2_tracking.csv"
]


# ============================================================
# YELLOW COLOUR SETTINGS
# ============================================================

LOWER_YELLOW = np.array([20, 80, 80])
UPPER_YELLOW = np.array([40, 255, 255])

MIN_AREA = 100


# ============================================================
# PROCESS CAMERA 1 AND CAMERA 2
# ============================================================

for i in range(2):

    VIDEO_FILE = VIDEO_FILES[i]
    OUTPUT_FILE = OUTPUT_FILES[i]

    print()
    print("Processing:", VIDEO_FILE)

    # --------------------------------------------------------
    # OPEN VIDEO
    # --------------------------------------------------------

    video = cv2.VideoCapture(VIDEO_FILE)

    if not video.isOpened():
        raise RuntimeError(
            "Could not open video: " + VIDEO_FILE
        )

    fps = video.get(cv2.CAP_PROP_FPS)

    print("FPS:", fps)


    # --------------------------------------------------------
    # CREATE CSV
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        newline=""
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "frame",
            "time",
            "x",
            "y"
        ])


        # ----------------------------------------------------
        # PROCESS FRAMES
        # ----------------------------------------------------

        frame_number = 0

        while True:

            success, frame = video.read()

            if not success:
                break


            # ------------------------------------------------
            # CONVERT TO HSV
            # ------------------------------------------------

            hsv = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2HSV
            )


            # ------------------------------------------------
            # FIND YELLOW
            # ------------------------------------------------

            mask = cv2.inRange(
                hsv,
                LOWER_YELLOW,
                UPPER_YELLOW
            )


            # ------------------------------------------------
            # CLEAN MASK
            # ------------------------------------------------

            kernel = np.ones(
                (5, 5),
                np.uint8
            )

            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel
            )

            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel
            )


            # ------------------------------------------------
            # FIND CONTOURS
            # ------------------------------------------------

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )


            if contours:

                largest_contour = max(
                    contours,
                    key=cv2.contourArea
                )

                area = cv2.contourArea(
                    largest_contour
                )


                if area >= MIN_AREA:

                    moments = cv2.moments(
                        largest_contour
                    )


                    if moments["m00"] != 0:

                        x = (
                            moments["m10"]
                            / moments["m00"]
                        )

                        y = (
                            moments["m01"]
                            / moments["m00"]
                        )

                        time = (
                            frame_number / fps
                        )


                        writer.writerow([
                            frame_number,
                            time,
                            x,
                            y
                        ])


            frame_number += 1


    # --------------------------------------------------------
    # CLOSE VIDEO
    # --------------------------------------------------------

    video.release()

    print(
        "Finished:",
        VIDEO_FILE
    )

    print(
        "Saved:",
        OUTPUT_FILE
    )


# ============================================================
# LOAD BOTH CSV FILES
# ============================================================

camera1 = pd.read_csv(
    "camera1_tracking.csv"
)

camera2 = pd.read_csv(
    "camera2_tracking.csv"
)


# ============================================================
# CAMERA 1 PLOT
# ============================================================

plt.figure()

plt.plot(
    camera1["x"],
    camera1["y"]
)

plt.xlabel(
    "X position (pixels)"
)

plt.ylabel(
    "Y position (pixels)"
)

plt.title(
    "Sponge Trajectory - CAMERA 1"
)

plt.gca().invert_yaxis()

plt.grid(True)

plt.show(block=False)


# ============================================================
# CAMERA 2 PLOT
# ============================================================

plt.figure()

plt.plot(
    camera2["x"],
    camera2["y"]
)

plt.xlabel(
    "X position (pixels)"
)

plt.ylabel(
    "Y position (pixels)"
)

plt.title(
    "Sponge Trajectory - CAMERA 2"
)

plt.gca().invert_yaxis()

plt.grid(True)

plt.show(block=False)


# ============================================================
# KEEP BOTH WINDOWS OPEN
# ============================================================

plt.show()


# ============================================================
# FINISHED
# ============================================================

print()
print("==============================")
print("BOTH CAMERAS PROCESSED")
print("==============================")
print()
print("Camera 1:")
print("camera1_tracking.csv")
print()
print("Camera 2:")
print("camera2_tracking.csv")