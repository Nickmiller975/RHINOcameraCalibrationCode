# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 15:20:21 2026

@author: jpmil
"""

# ============================================================
# 04_record_experiment.py
# ============================================================
#
# PURPOSE:
# Record two cameras simultaneously.
#
# OUTPUT:
# camera1.mp4
# camera2.mp4
#
# Press Q to stop recording.
#
# ============================================================

import cv2


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

CAMERA_1_ID = 0
CAMERA_2_ID = 1

WIDTH = 1920
HEIGHT = 1080

FPS = 60

OUTPUT_1 = "camera1.mp4"
OUTPUT_2 = "camera2.mp4"


# ------------------------------------------------------------
# OPEN CAMERAS
# ------------------------------------------------------------

camera1 = cv2.VideoCapture(
    CAMERA_1_ID,
    cv2.CAP_DSHOW
)

camera2 = cv2.VideoCapture(
    CAMERA_2_ID,
    cv2.CAP_DSHOW
)


if not camera1.isOpened():
    raise RuntimeError("Could not open Camera 1.")

if not camera2.isOpened():
    raise RuntimeError("Could not open Camera 2.")


# ------------------------------------------------------------
# SET CAMERA SETTINGS
# ------------------------------------------------------------

for camera in [camera1, camera2]:

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        HEIGHT
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        FPS
    )


# ------------------------------------------------------------
# VIDEO WRITERS
# ------------------------------------------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer1 = cv2.VideoWriter(
    OUTPUT_1,
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)

writer2 = cv2.VideoWriter(
    OUTPUT_2,
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)


print()
print("Recording started.")
print("Perform the LED synchronisation flash.")
print("Press Q to stop.")


# ------------------------------------------------------------
# RECORD
# ------------------------------------------------------------

while True:

    success1, frame1 = camera1.read()
    success2, frame2 = camera2.read()

    if not success1 or not success2:
        print("Camera read failure.")
        break

    writer1.write(frame1)
    writer2.write(frame2)

    # Display reduced versions
    display1 = cv2.resize(frame1, (640, 360))
    display2 = cv2.resize(frame2, (640, 360))

    cv2.imshow(
        "Camera 1",
        display1
    )

    cv2.imshow(
        "Camera 2",
        display2
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ------------------------------------------------------------
# CLEAN UP
# ------------------------------------------------------------

camera1.release()
camera2.release()

writer1.release()
writer2.release()

cv2.destroyAllWindows()

print()
print("Recording finished.")
print("Saved:")
print(OUTPUT_1)
print(OUTPUT_2)