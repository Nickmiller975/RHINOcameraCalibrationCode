# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 12:02:21 2026

@author: jpmil
"""
"""
pipeline.py

============================================================================
MULTI-CAMERA 3D TRACKING PIPELINE
============================================================================

Reconstructs the 3D trajectory of a tracked object from videos of N >= 2
synchronised cameras. The object can be either:

    * an ArUco marker (choose its ID), or
    * a coloured region (choose its colour).

The tracking method is selected in config.py via TRACKING_METHOD.

Stages (toggle in config.py):

    1. Intrinsic calibration   (checkerboard photos -> K + distortion)
    2. Environment pose        (reference photo -> camera pose in room coords)
    3. Synchronisation         (ArUco motion correlation between cameras)
    4. Object tracking         (per-camera tracking of the chosen target)
    5. Triangulation           (combine tracking into 3D trajectory)
    6. Quality report          (reproject 3D points, report RMS per camera)

All user settings live in config.py. All outputs go under outputs/ with
sub-folders per stage.
"""

import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg


# ============================================================================
# STARTUP UTILITIES
# ============================================================================

def print_banner(text):
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


def check_dependencies():
    problems = []
    if not hasattr(cv2, "aruco"):
        problems.append(
            "cv2.aruco missing. Install 'opencv-contrib-python' "
            "(NOT plain 'opencv-python')."
        )
    if problems:
        print_banner("MISSING DEPENDENCIES")
        for p in problems:
            print(" -", p)
        sys.exit(1)


def create_folder_skeleton():
    hints = [
        (cfg.PROJECT_ROOT / "calibration_photos" / "camera_01",
         "Put the checkerboard photos for camera 01 here.\n"),
        (cfg.PROJECT_ROOT / "calibration_photos" / "camera_02",
         "Put the checkerboard photos for camera 02 here.\n"),
        (cfg.PROJECT_ROOT / "calibration_photos" / "camera_03",
         "Put the checkerboard photos for camera 03 here.\n"),
        (cfg.PROJECT_ROOT / "reference_photos",
         "One reference photo per camera, named exactly:\n"
         "  camera_01_reference.jpg / .jpeg / .png\n"
         "  camera_02_reference.jpg\n"
         "  camera_03_reference.jpg\n"),
        (cfg.PROJECT_ROOT / "recordings",
         "One video per camera, named exactly:\n"
         "  camera_01_recording.mp4\n"
         "  camera_02_recording.mp4\n"
         "  camera_03_recording.mp4\n"),
    ]
    for folder, hint in hints:
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / "PLACE_FILES_HERE.txt"
        if not f.exists():
            f.write_text(hint, encoding="utf-8")

    for name in ("intrinsic_calibration", "environment_pose",
                 "synchronisation", "object_tracking",
                 "triangulation", "quality_report"):
        (cfg.PROJECT_ROOT / "outputs" / name).mkdir(parents=True, exist_ok=True)


def output_path(*parts):
    full = cfg.PROJECT_ROOT / "outputs"
    for p in parts:
        full = full / p
    full.parent.mkdir(parents=True, exist_ok=True)
    return full


def camera_number(name):
    digits = "".join(c for c in name if c.isdigit())
    return int(digits) if digits else 0


def camera_tag(name):
    return f"{camera_number(name):02d}"


# ============================================================================
# STAGE 1: INTRINSIC CALIBRATION (unchanged from previous version)
# ============================================================================

def calibrate_one_camera(camera_name, settings):
    folder = Path(settings["calibration_photos_folder"])
    out = output_path(
        "intrinsic_calibration",
        f"camera_{camera_tag(camera_name)}_intrinsic_calibration.npz",
    )
    if not folder.is_dir():
        raise FileNotFoundError(f"{camera_name}: missing {folder}")

    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        images.extend(folder.glob(ext))
    images = sorted(set(images))
    print(f"\n{camera_name}: {len(images)} images in {folder}")
    if not images:
        raise RuntimeError(f"{camera_name}: no images")

    cols, rows = cfg.CHECKERBOARD_INTERNAL_CORNERS
    obj_single = np.zeros((cols * rows, 3), np.float32)
    obj_single[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj_single *= cfg.CHECKERBOARD_SQUARE_SIZE_M

    obj_pts, img_pts, img_size = [], [], None
    for f in images:
        img = cv2.imread(str(f))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        if img_size is None:
            img_size = size
        elif size != img_size:
            continue
        ok, corners = cv2.findChessboardCorners(
            gray, cfg.CHECKERBOARD_INTERNAL_CORNERS, None
        )
        if not ok:
            continue
        refined = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        obj_pts.append(obj_single.copy())
        img_pts.append(refined)

    if len(obj_pts) < cfg.MIN_INTRINSIC_CALIBRATION_IMAGES:
        raise RuntimeError(
            f"{camera_name}: only {len(obj_pts)} usable images, "
            f"need {cfg.MIN_INTRINSIC_CALIBRATION_IMAGES}"
        )

    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, img_size, None, None
    )
    total_sq, total_n = 0.0, 0
    for i in range(len(obj_pts)):
        proj, _ = cv2.projectPoints(obj_pts[i], rvecs[i], tvecs[i], K, D)
        obs = img_pts[i].reshape(-1, 2)
        proj = proj.reshape(-1, 2)
        total_sq += float(np.sum((obs - proj) ** 2))
        total_n += len(obs)
    overall = float(np.sqrt(total_sq / total_n))
    print(f"{camera_name}: RMS = {overall:.4f} px")

    np.savez(str(out), K=K, distortion=D,
             image_width=img_size[0], image_height=img_size[1],
             reprojection_rms=overall, camera_name=camera_name)
    return {"K": K, "distortion": D,
            "image_width": int(img_size[0]), "image_height": int(img_size[1])}


def load_intrinsic(camera_name):
    p = output_path("intrinsic_calibration",
                    f"camera_{camera_tag(camera_name)}_intrinsic_calibration.npz")
    if not p.exists():
        raise FileNotFoundError(f"{camera_name}: missing {p}")
    d = np.load(p)
    return {"K": d["K"], "distortion": d["distortion"],
            "image_width": int(d["image_width"]),
            "image_height": int(d["image_height"])}


def stage_intrinsic_calibration():
    print_banner("STAGE 1 — INTRINSIC CALIBRATION")
    for name, s in cfg.CAMERAS.items():
        try:
            calibrate_one_camera(name, s)
        except Exception as e:
            print(f"\nERROR — {name}: {e}")


# ============================================================================
# STAGE 2: ENVIRONMENT POSE (unchanged except for naming)
# ============================================================================

def get_aruco_dictionary():
    if not hasattr(cv2.aruco, cfg.ARUCO_DICTIONARY_NAME):
        raise ValueError(f"Unknown dictionary: {cfg.ARUCO_DICTIONARY_NAME}")
    return cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, cfg.ARUCO_DICTIONARY_NAME)
    )


def get_marker_world_corners(marker_id):
    m = cfg.MARKERS[marker_id]
    x, y, z = m["centre"]
    h = cfg.ARUCO_MARKER_SIZE_M / 2.0
    if m["plane"] == "YZ":
        c = np.array([[x, y - h, z + h], [x, y + h, z + h],
                      [x, y + h, z - h], [x, y - h, z - h]], np.float32)
    elif m["plane"] == "XZ":
        c = np.array([[x - h, y, z + h], [x + h, y, z + h],
                      [x + h, y, z - h], [x - h, y, z - h]], np.float32)
    else:
        raise ValueError(f"Marker {marker_id}: bad plane")
    if m["direction"] == -1:
        c = c[[1, 0, 3, 2]]
    return np.roll(c, shift=m["corner_shift"], axis=0)


def rotation_from_euler_deg(angles):
    ax, ay, az = np.radians(angles)
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def get_box_world_corners(box):
    w, d, h = np.asarray(box["dimensions"], float)
    local = np.array([
        [-w/2, -d/2, -h/2], [ w/2, -d/2, -h/2],
        [ w/2,  d/2, -h/2], [-w/2,  d/2, -h/2],
        [-w/2, -d/2,  h/2], [ w/2, -d/2,  h/2],
        [ w/2,  d/2,  h/2], [-w/2,  d/2,  h/2],
    ], float)
    R = rotation_from_euler_deg(box["orientation"])
    return ((R @ local.T).T + np.asarray(box["centre"], float)).astype(np.float32)


def detect_colour_regions(image, colour):
    if colour not in cfg.COLOUR_RANGES:
        raise ValueError(f"No HSV range for '{colour}'")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in cfg.COLOUR_RANGES[colour]:
        mask = cv2.bitwise_or(
            mask, cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        )
    k = np.ones((cfg.COLOUR_MASK_KERNEL_SIZE,) * 2, np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for c in contours:
        if cv2.contourArea(c) < cfg.MIN_BOX_CONTOUR_AREA_PX:
            continue
        x, y, w, h = cv2.boundingRect(c)
        m = cv2.moments(c)
        centre = (np.array([m["m10"]/m["m00"], m["m01"]/m["m00"]])
                  if m["m00"] != 0 else np.array([x + w/2, y + h/2]))
        results.append({"bounding_box": (x, y, w, h),
                        "centre_px": centre,
                        "area_px": float(cv2.contourArea(c)),
                        "contour": c})
    return results, mask


def detect_box_corner_candidates(image, bb):
    x, y, w, h = bb
    H, W = image.shape[:2]
    p = cfg.BOX_CORNER_ROI_PADDING_PX
    x0, y0 = max(0, x - p), max(0, y - p)
    x1, y1 = min(W, x + w + p), min(H, y + h + p)
    roi = image[y0:y1, x0:x1]
    if roi.size == 0:
        return np.empty((0, 2), np.float32)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, cfg.BOX_CORNER_EDGE_LOW_THRESHOLD,
                     cfg.BOX_CORNER_EDGE_HIGH_THRESHOLD)
    mask = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    feats = cv2.goodFeaturesToTrack(
        gray, maxCorners=cfg.BOX_CORNER_MAX_FEATURES,
        qualityLevel=cfg.BOX_CORNER_QUALITY_LEVEL,
        minDistance=cfg.BOX_CORNER_MIN_DISTANCE_PX,
        mask=mask, blockSize=5, useHarrisDetector=False,
    )
    if feats is None:
        return np.empty((0, 2), np.float32)
    pts = feats.reshape(-1, 2)
    pts[:, 0] += x0; pts[:, 1] += y0
    return pts.astype(np.float32)


def project_world_point(pt, pose, calib):
    proj, _ = cv2.projectPoints(
        np.asarray(pt, np.float32).reshape(1, 3),
        pose["rvec"], pose["t"], calib["K"], calib["distortion"],
    )
    return proj.reshape(2)


def match_projected_box_corners(image, box, calib, pose, candidates):
    expected = project_world_point(box["centre"], pose, calib)
    if not candidates:
        return None
    distances = [np.linalg.norm(c["centre_px"] - expected) for c in candidates]
    best = int(np.argmin(distances))
    if distances[best] > cfg.MAX_BOX_MATCH_DISTANCE_PX:
        return None
    region = candidates.pop(best)
    pts = detect_box_corner_candidates(image, region["bounding_box"])
    if len(pts) == 0:
        return None
    world = get_box_world_corners(box)
    proj, _ = cv2.projectPoints(world, pose["rvec"], pose["t"],
                                calib["K"], calib["distortion"])
    proj = proj.reshape(-1, 2)
    cam_coords = (pose["R"] @ world.T + pose["t"]).T
    H, W = image.shape[:2]
    matches = []
    for ci, pred in enumerate(proj):
        if cam_coords[ci, 2] <= 0: continue
        if not (0 <= pred[0] < W and 0 <= pred[1] < H): continue
        for ki, obs in enumerate(pts):
            d = float(np.linalg.norm(pred - obs))
            if d <= cfg.BOX_CORNER_SEARCH_RADIUS_PX:
                matches.append((d, ci, ki))
    matches.sort(key=lambda t: t[0])
    used_w, used_i = set(), set()
    obj, img = [], []
    for _, ci, ki in matches:
        if ci in used_w or ki in used_i: continue
        used_w.add(ci); used_i.add(ki)
        obj.append(world[ci]); img.append(pts[ki])
    if not obj:
        return None
    return {"object_points": np.asarray(obj, np.float32),
            "image_points":  np.asarray(img, np.float32)}


def estimate_aruco_pose(camera_name, calib, image):
    detector = cv2.aruco.ArucoDetector(
        get_aruco_dictionary(), cv2.aruco.DetectorParameters()
    )
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        raise RuntimeError(f"{camera_name}: no markers detected")
    print(f"{camera_name}: marker IDs {ids.ravel().tolist()}")

    obj, img, mids, used = [], [], [], []
    for c, m in zip(corners, ids):
        mid = int(m[0])
        if mid not in cfg.MARKERS:
            continue
        img.extend(c.reshape(4, 2).astype(np.float32))
        obj.extend(get_marker_world_corners(mid))
        mids.extend([mid] * 4)
        used.append(mid)
    if len(used) < 2:
        raise RuntimeError(f"{camera_name}: need >= 2 configured markers")

    obj = np.asarray(obj, np.float32).reshape(-1, 3)
    img = np.asarray(img, np.float32).reshape(-1, 2)
    mids = np.asarray(mids, int)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj, img, calib["K"], calib["distortion"],
        iterationsCount=cfg.ARUCO_RANSAC_ITERATIONS,
        reprojectionError=cfg.ARUCO_RANSAC_REPROJECTION_PX,
        confidence=cfg.ARUCO_RANSAC_CONFIDENCE,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None:
        raise RuntimeError(f"{camera_name}: solvePnPRansac failed")
    idx = inliers.ravel()
    if (len(idx) < cfg.ARUCO_MIN_INLIER_CORNERS
            or len(np.unique(mids[idx])) < cfg.ARUCO_MIN_INLIER_MARKERS):
        raise RuntimeError(f"{camera_name}: too few inliers")

    inlier_obj = obj[idx]
    inlier_img = img[idx]
    if hasattr(cv2, "solvePnPRefineLM"):
        rvec, tvec = cv2.solvePnPRefineLM(
            inlier_obj, inlier_img, calib["K"], calib["distortion"], rvec, tvec
        )

    R, _ = cv2.Rodrigues(rvec)
    pos = -R.T @ tvec

    proj_all, _ = cv2.projectPoints(obj, rvec, tvec, calib["K"], calib["distortion"])
    rms_all = float(np.sqrt(np.mean(
        np.linalg.norm(img - proj_all.reshape(-1, 2), axis=1) ** 2)))
    proj_in, _ = cv2.projectPoints(inlier_obj, rvec, tvec, calib["K"], calib["distortion"])
    rms_in = float(np.sqrt(np.mean(
        np.linalg.norm(inlier_img - proj_in.reshape(-1, 2), axis=1) ** 2)))

    print(f"{camera_name}: position {np.round(pos.ravel(), 4)} m, "
          f"RMS all {rms_all:.3f} px, inliers {rms_in:.3f} px")

    return {"R": R, "rvec": rvec, "t": tvec,
            "camera_position": pos,
            "reprojection_rms_all": rms_all,
            "reprojection_rms_inliers": rms_in,
            "marker_ids": np.array(used),
            "inlier_indices": idx,
            "aruco_object_points": obj,
            "aruco_image_points": img,
            "aruco_inlier_object_points": inlier_obj,
            "aruco_inlier_image_points": inlier_img,
            "box_corner_matches": 0,
            "box_corner_inliers": 0}


def refine_pose_with_boxes(camera_name, image, calib, pose):
    if not cfg.USE_COLOURED_BOXES or not cfg.BOXES:
        return pose
    by_colour = {}
    for b in cfg.BOXES.values():
        c = b["colour"].lower()
        if c not in by_colour:
            by_colour[c], _ = detect_colour_regions(image, c)
    box_obj, box_img, matched = [], [], 0
    for name, b in cfg.BOXES.items():
        c = b["colour"].lower()
        m = match_projected_box_corners(image, b, calib, pose, by_colour[c])
        if m is None: continue
        n = len(m["object_points"])
        matched += n
        box_obj.extend(m["object_points"])
        box_img.extend(m["image_points"])
        print(f"{camera_name}/{name}: {n} matches")
    pose["box_corner_matches"] = matched
    pose["box_corner_inliers"] = 0
    if matched < cfg.MIN_BOX_CORNERS_FOR_REFINEMENT:
        return pose
    comb_obj = np.vstack([pose["aruco_inlier_object_points"],
                          np.asarray(box_obj, np.float32)]).astype(np.float32)
    comb_img = np.vstack([pose["aruco_inlier_image_points"],
                          np.asarray(box_img, np.float32)]).astype(np.float32)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        comb_obj, comb_img, calib["K"], calib["distortion"],
        iterationsCount=cfg.ARUCO_RANSAC_ITERATIONS,
        reprojectionError=cfg.ARUCO_RANSAC_REPROJECTION_PX,
        confidence=cfg.ARUCO_RANSAC_CONFIDENCE,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None:
        return pose
    idx = inliers.ravel()
    inlier_obj = comb_obj[idx]
    inlier_img = comb_img[idx]
    if hasattr(cv2, "solvePnPRefineLM"):
        rvec, tvec = cv2.solvePnPRefineLM(
            inlier_obj, inlier_img, calib["K"], calib["distortion"], rvec, tvec
        )
    R, _ = cv2.Rodrigues(rvec)
    pos = -R.T @ tvec
    proj, _ = cv2.projectPoints(comb_obj, rvec, tvec, calib["K"], calib["distortion"])
    rms_all = float(np.sqrt(np.mean(
        np.linalg.norm(comb_img - proj.reshape(-1, 2), axis=1) ** 2)))
    proj_in, _ = cv2.projectPoints(inlier_obj, rvec, tvec, calib["K"], calib["distortion"])
    rms_in = float(np.sqrt(np.mean(
        np.linalg.norm(inlier_img - proj_in.reshape(-1, 2), axis=1) ** 2)))
    box_inliers = int(np.sum(idx >= len(pose["aruco_inlier_object_points"])))
    pose.update({"R": R, "rvec": rvec, "t": tvec,
                 "camera_position": pos,
                 "reprojection_rms_all": rms_all,
                 "reprojection_rms_inliers": rms_in,
                 "box_corner_matches": matched,
                 "box_corner_inliers": box_inliers})
    print(f"{camera_name}: box refinement {matched}/{box_inliers}, "
          f"RMS {rms_in:.3f} px")
    return pose


def draw_projected_box(image, box, calib, pose, colour):
    world = get_box_world_corners(box)
    proj, _ = cv2.projectPoints(world, pose["rvec"], pose["t"],
                                calib["K"], calib["distortion"])
    proj = np.round(proj.reshape(-1, 2)).astype(int)
    cc = (pose["R"] @ world.T + pose["t"]).T
    front = cc[:, 2] > 0
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for a, b in edges:
        if front[a] and front[b]:
            cv2.line(image, tuple(proj[a]), tuple(proj[b]), colour, 2)
    for i, p in enumerate(proj):
        if front[i]:
            cv2.circle(image, tuple(p), 4, colour, -1)


def save_pose(camera_name, pose):
    p = output_path("environment_pose",
                    f"camera_{camera_tag(camera_name)}_aruco_pose.npz")
    np.savez(str(p),
             R=pose["R"], rvec=pose["rvec"], t=pose["t"],
             camera_position=pose["camera_position"],
             reprojection_rms_all=pose["reprojection_rms_all"],
             reprojection_rms_inliers=pose["reprojection_rms_inliers"],
             marker_ids=pose["marker_ids"],
             inlier_indices=pose["inlier_indices"],
             aruco_object_points=pose["aruco_object_points"],
             aruco_image_points=pose["aruco_image_points"],
             aruco_inlier_object_points=pose["aruco_inlier_object_points"],
             aruco_inlier_image_points=pose["aruco_inlier_image_points"],
             box_corner_matches=pose["box_corner_matches"],
             box_corner_inliers=pose["box_corner_inliers"])


def process_one_pose(camera_name, settings):
    calib = load_intrinsic(camera_name)
    img_path = Path(settings["reference_photo"])
    if not img_path.exists():
        raise FileNotFoundError(f"{camera_name}: missing {img_path}")
    image = cv2.imread(str(img_path))
    if image is None:
        raise RuntimeError(f"{camera_name}: cannot read image")
    h, w = image.shape[:2]
    if (w != calib["image_width"]) or (h != calib["image_height"]):
        raise ValueError(
            f"{camera_name}: reference photo {w}x{h} does not match "
            f"calibration {calib['image_width']}x{calib['image_height']}"
        )
    pose = estimate_aruco_pose(camera_name, calib, image)
    pose = refine_pose_with_boxes(camera_name, image, calib, pose)
    save_pose(camera_name, pose)

    diag = image.copy()
    det = cv2.aruco.ArucoDetector(get_aruco_dictionary(),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(image)
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(diag, corners, ids)
    cv2.drawFrameAxes(diag, calib["K"], calib["distortion"],
                      pose["rvec"], pose["t"], cfg.CAMERA_AXIS_LENGTH_M)
    if cfg.DRAW_PROJECTED_BOX_GEOMETRY and cfg.USE_COLOURED_BOXES:
        palette = {"red": (0,0,255), "orange": (0,140,255), "green": (0,200,0),
                   "blue": (255,100,0), "yellow": (0,255,255)}
        for b in cfg.BOXES.values():
            draw_projected_box(diag, b, calib, pose,
                               palette.get(b["colour"].lower(), (255,255,255)))
    cv2.imwrite(str(output_path(
        "environment_pose",
        f"camera_{camera_tag(camera_name)}_pose_environment_check.jpg")), diag)

    corner_diag = image.copy()
    if ids is not None:
        for c, mid in zip(corners, ids):
            i = int(mid[0])
            for k, p in enumerate(c.reshape(4, 2).astype(int)):
                cv2.circle(corner_diag, tuple(p), 7, (0, 0, 255), -1)
                cv2.putText(corner_diag, f"{i}:{k}", (p[0] + 8, p[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(output_path(
        "environment_pose",
        f"camera_{camera_tag(camera_name)}_aruco_corner_indices.jpg")), corner_diag)


def stage_environment_pose():
    print_banner("STAGE 2 — ENVIRONMENT POSE")
    for name, s in cfg.CAMERAS.items():
        try:
            process_one_pose(name, s)
        except Exception as e:
            print(f"\nERROR — {name}: {e}")


# ============================================================================
# STAGE 3: SYNCHRONISATION (ArUco marker motion correlation — unchanged logic)
# ============================================================================

def create_aruco_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, cfg.ARUCO_DICTIONARY_NAME)
    )
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        return cv2.aruco.ArucoDetector(dictionary, params), dictionary, params
    params = cv2.aruco.DetectorParameters_create()
    return None, dictionary, params


def detect_markers_in_frame(frame, det, dictionary, params):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if det is not None:
        return det.detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def track_aruco_in_video(video_path, camera_name, output_csv, marker_id):
    """Generic ArUco-marker tracker used for sync AND object tracking."""
    print(f"\n{camera_name}: tracking ArUco {marker_id} in {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"{camera_name}: cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"{camera_name}: cannot read fps")

    det, dictionary, params = create_aruco_detector()
    times, xs, ys = [], [], []
    n_frames = 0
    n_det = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        t = n_frames / fps
        corners, ids = detect_markers_in_frame(frame, det, dictionary, params)
        found = False
        if ids is not None:
            for i, mid in enumerate(ids.flatten()):
                if int(mid) == marker_id:
                    c = corners[i][0]
                    xs.append(float(np.mean(c[:, 0])))
                    ys.append(float(np.mean(c[:, 1])))
                    n_det += 1
                    found = True
                    break
        if not found:
            xs.append(np.nan); ys.append(np.nan)
        times.append(t)
        n_frames += 1
        if n_frames % 500 == 0:
            print(f"  {camera_name}: {n_frames}/{total} frames")

    cap.release()
    df = pd.DataFrame({"time": times, "x": xs, "y": ys})
    df.to_csv(output_csv, index=False)
    pct = 100.0 * n_det / max(n_frames, 1)
    print(f"{camera_name}: detected {n_det}/{n_frames} ({pct:.1f}%), saved {output_csv}")
    return times, np.array(xs), np.array(ys), fps, pct


def track_colour_in_video(video_path, camera_name, output_csv, colour_name, min_area_px):
    """Generic colour-blob tracker used for object tracking."""
    print(f"\n{camera_name}: tracking colour '{colour_name}' in {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"{camera_name}: cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"{camera_name}: cannot read fps")

    if colour_name not in cfg.COLOUR_RANGES:
        cap.release()
        raise ValueError(f"No HSV range for '{colour_name}'")
    ranges = cfg.COLOUR_RANGES[colour_name]
    kernel = np.ones((cfg.COLOUR_MASK_KERNEL_SIZE,) * 2, np.uint8)

    times, xs, ys = [], [], []
    n_frames = 0
    n_det = 0
    last_pt = None

    while True:
        ret, frame = cap.read()
        if not ret: break
        t = n_frames / fps
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask = cv2.bitwise_or(
                mask, cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        pt = None
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= min_area_px:
                m = cv2.moments(largest)
                if m["m00"] != 0:
                    pt = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        # Reject large jumps.
        if pt is not None and last_pt is not None:
            if np.linalg.norm(pt - last_pt) > cfg.MAX_FRAME_TO_FRAME_JUMP_PX:
                pt = None
        if pt is None:
            xs.append(np.nan); ys.append(np.nan)
        else:
            xs.append(float(pt[0])); ys.append(float(pt[1]))
            last_pt = pt
            n_det += 1
        times.append(t)
        n_frames += 1
        if n_frames % 500 == 0:
            print(f"  {camera_name}: {n_frames}/{total} frames")

    cap.release()
    df = pd.DataFrame({"time": times, "x": xs, "y": ys})
    df.to_csv(output_csv, index=False)
    pct = 100.0 * n_det / max(n_frames, 1)
    print(f"{camera_name}: colour detections {n_det}/{n_frames} ({pct:.1f}%)")
    return times, np.array(xs), np.array(ys), fps, pct


def compute_motion_speed(t, x, y):
    xf = pd.Series(x).interpolate(
        limit=cfg.SYNCHRONISATION_MAX_MISSING_FRAMES, limit_area="inside"
    ).to_numpy()
    yf = pd.Series(y).interpolate(
        limit=cfg.SYNCHRONISATION_MAX_MISSING_FRAMES, limit_area="inside"
    ).to_numpy()
    valid = np.isfinite(xf) & np.isfinite(yf)
    t = np.asarray(t)
    if len(t) < 3:
        return np.full_like(t, np.nan, dtype=float)
    dx = np.gradient(xf, t)
    dy = np.gradient(yf, t)
    speed = np.sqrt(dx ** 2 + dy ** 2)
    speed[~valid] = np.nan
    speed = pd.Series(speed).rolling(window=5, center=True, min_periods=1
                                    ).median().to_numpy()
    speed[~valid] = np.nan
    return speed


def standardise(values):
    v = np.asarray(values, float)
    m, s = np.mean(v), np.std(v)
    if not np.isfinite(s) or s < 1e-9:
        return None
    return (v - m) / s


def interpolate_motion(t_src, m_src, grid):
    valid = np.isfinite(m_src)
    t_src, m_src = t_src[valid], m_src[valid]
    if len(t_src) < 2:
        return np.full(len(grid), np.nan)
    out = np.interp(grid, t_src, m_src)
    r = np.searchsorted(t_src, grid)
    l = np.clip(r - 1, 0, len(t_src) - 1)
    r = np.clip(r, 0, len(t_src) - 1)
    d = np.minimum(np.abs(grid - t_src[l]), np.abs(grid - t_src[r]))
    ok = ((grid >= t_src[0]) & (grid <= t_src[-1])
          & (d <= cfg.SYNCHRONISATION_MAX_SAMPLE_GAP_S))
    out[~ok] = np.nan
    return out


def estimate_offset_between(t1, m1, t2, m2, fps1, fps2):
    dt = 1.0 / min(fps1, fps2)
    offsets = np.arange(
        -cfg.SYNCHRONISATION_MAX_OFFSET_S,
        cfg.SYNCHRONISATION_MAX_OFFSET_S + cfg.SYNCHRONISATION_OFFSET_STEP_S / 2,
        cfg.SYNCHRONISATION_OFFSET_STEP_S,
    )
    used_off, corr = [], []
    for off in offsets:
        start = max(t1.min(), t2.min() + off)
        end = min(t1.max(), t2.max() + off)
        if end <= start: continue
        grid = np.arange(start, end, dt)
        if len(grid) < cfg.SYNCHRONISATION_MIN_OVERLAP: continue
        a = interpolate_motion(t1, m1, grid)
        b = interpolate_motion(t2, m2, grid - off)
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() < cfg.SYNCHRONISATION_MIN_OVERLAP: continue
        sa, sb = standardise(a[valid]), standardise(b[valid])
        if sa is None or sb is None: continue
        c = np.corrcoef(sa, sb)[0, 1]
        if np.isfinite(c):
            used_off.append(off); corr.append(c)
    if not corr:
        raise RuntimeError("No valid offset found")
    corr = np.array(corr); used_off = np.array(used_off)
    best = int(np.argmax(corr))
    return float(used_off[best]), float(corr[best]), used_off, corr


def stage_synchronisation():
    print_banner("STAGE 3 — SYNCHRONISATION")
    paths = {}
    for name, s in cfg.CAMERAS.items():
        recording = Path(s["recording"])
        if not recording.exists():
            print(f"{name}: recording missing, skipping")
            continue
        csv = output_path(
            "synchronisation",
            f"camera_{camera_tag(name)}_sync_marker_"
            f"{cfg.SYNCHRONISATION_MARKER_ID}_tracking.csv",
        )
        try:
            t, x, y, fps, pct = track_aruco_in_video(
                recording, name, csv, cfg.SYNCHRONISATION_MARKER_ID
            )
            paths[name] = (t, x, y, fps, pct, csv)
        except Exception as e:
            print(f"\nERROR — {name}: {e}")

    if len(paths) < 2:
        print("Synchronisation needs >= 2 tracking streams. Skipping.")
        return

    names = list(paths.keys())
    ref = names[0]
    t_ref = paths[ref][0]
    m_ref = compute_motion_speed(t_ref, paths[ref][1], paths[ref][2])
    fps_ref = paths[ref][3]

    estimates = []
    plot_data = []
    for other in names[1:]:
        t_o, x_o, y_o, fps_o = paths[other][:4]
        m_o = compute_motion_speed(t_o, x_o, y_o)
        try:
            off, corr, used_off, corrs = estimate_offset_between(
                t_ref, m_ref, t_o, m_o, fps_ref, fps_o
            )
            print(f"  {ref} vs {other}: offset {off:+.3f} s, corr {corr:.3f}")
            estimates.append({
                "reference_camera": ref,
                "other_camera": other,
                "time_offset_to_add_to_other_s": off,
                "peak_motion_correlation": corr,
            })
            plot_data.append((other, off, corr, used_off, corrs))
        except Exception as e:
            print(f"  {ref} vs {other}: {e}")

    if not estimates:
        return
    df = pd.DataFrame(estimates)
    est_path = output_path("synchronisation", "synchronisation_estimates.csv")
    df.to_csv(est_path, index=False)
    print(f"Saved {est_path}")

    if plot_data:
        other, off, corr, used_off, corrs = plot_data[0]
        start = max(t_ref.min(), paths[other][0].min() + off)
        end = min(t_ref.max(), paths[other][0].max() + off)
        if end > start:
            dt = 1.0 / min(fps_ref, paths[other][3])
            grid = np.arange(start, end, dt)
            a = interpolate_motion(t_ref, m_ref, grid)
            b = interpolate_motion(paths[other][0],
                                   compute_motion_speed(*paths[other][:3]),
                                   grid - off)
            valid = np.isfinite(a) & np.isfinite(b)
            if valid.sum() > 1:
                sa = standardise(a[valid])
                sb = standardise(b[valid])
                fig, ax = plt.subplots(2, 1, figsize=(11, 7))
                ax[0].plot(grid[valid], sa, label=ref)
                ax[0].plot(grid[valid], sb, label=f"{other} (offset)")
                ax[0].set_xlabel("Reference time (s)")
                ax[0].set_ylabel("Standardised speed")
                ax[0].set_title(
                    f"Sync marker {cfg.SYNCHRONISATION_MARKER_ID}: "
                    f"{ref} vs {other} (offset {off:+.3f} s, corr {corr:.3f})"
                )
                ax[0].legend(); ax[0].grid(alpha=0.3)
                ax[1].plot(used_off, corrs)
                ax[1].axvline(off, ls="--", label=f"best {off:+.3f} s")
                ax[1].set_xlabel("Offset added to other camera (s)")
                ax[1].set_ylabel("Correlation")
                ax[1].legend(); ax[1].grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(output_path("synchronisation",
                                        "synchronisation_motion_plot.png"), dpi=150)
                plt.close(fig)


# ============================================================================
# STAGE 4: OBJECT TRACKING (generic — dispatch by TRACKING_METHOD)
# ============================================================================

def track_object_in_video(video_path, camera_name, output_csv):
    """Dispatch to the appropriate tracker using cfg.TRACKING_METHOD."""
    method = cfg.TRACKING_METHOD.lower()
    if method == "aruco":
        return track_aruco_in_video(
            video_path, camera_name, output_csv, cfg.OBJECT_ARUCO_MARKER_ID
        )
    if method == "colour" or method == "color":
        return track_colour_in_video(
            video_path, camera_name, output_csv,
            cfg.OBJECT_COLOUR_NAME, cfg.OBJECT_MIN_CONTOUR_AREA_PX
        )
    raise ValueError(
        f"TRACKING_METHOD='{cfg.TRACKING_METHOD}' is not supported. "
        "Use 'aruco' or 'colour'."
    )


def stage_object_tracking():
    print_banner(f"STAGE 4 — OBJECT TRACKING (method: {cfg.TRACKING_METHOD})")
    for name, s in cfg.CAMERAS.items():
        recording = Path(s["recording"])
        if not recording.exists():
            print(f"{name}: recording missing, skipping")
            continue
        csv = output_path(
            "object_tracking",
            f"camera_{camera_tag(name)}_object_tracking.csv",
        )
        try:
            track_object_in_video(recording, name, csv)
        except Exception as e:
            print(f"\nERROR — {name}: {e}")


# ============================================================================
# STAGE 5: TRIANGULATION
# ============================================================================

def load_calib_pose(camera_name):
    cp = output_path("intrinsic_calibration",
                     f"camera_{camera_tag(camera_name)}_intrinsic_calibration.npz")
    pp = output_path("environment_pose",
                     f"camera_{camera_tag(camera_name)}_aruco_pose.npz")
    if not cp.exists(): raise FileNotFoundError(f"{camera_name}: missing {cp}")
    if not pp.exists(): raise FileNotFoundError(f"{camera_name}: missing {pp}")
    c = np.load(cp); p = np.load(pp)
    R = p["R"]; t = p["t"].reshape(3, 1)
    return {"K": c["K"], "distortion": c["distortion"],
            "R": R, "t": t, "P": c["K"] @ np.hstack((R, t))}


def load_object_tracking(camera_name):
    p = output_path("object_tracking",
                    f"camera_{camera_tag(camera_name)}_object_tracking.csv")
    if not p.exists():
        raise FileNotFoundError(f"{camera_name}: missing {p}")
    df = pd.read_csv(p).dropna(subset=["time", "x", "y"])
    for c in ("time", "x", "y"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["time", "x", "y"]).sort_values("time").reset_index(drop=True)


def load_offsets():
    p = output_path("synchronisation", "synchronisation_estimates.csv")
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    return {row["other_camera"]: float(row["time_offset_to_add_to_other_s"])
            for _, row in df.iterrows()}


def triangulate_pair(dfa, dfb, offa, offb, Pa, Pb, t):
    ta = dfa["time"].to_numpy() + offa
    tb = dfb["time"].to_numpy() + offb
    ia = int(np.argmin(np.abs(ta - t)))
    ib = int(np.argmin(np.abs(tb - t)))
    if abs(ta[ia] - t) > cfg.MAX_TIME_MATCH_DIFFERENCE_S: return None
    if abs(tb[ib] - t) > cfg.MAX_TIME_MATCH_DIFFERENCE_S: return None
    pa = np.array([[dfa.iloc[ia]["x"], dfa.iloc[ia]["y"]]], np.float32).reshape(2, 1)
    pb = np.array([[dfb.iloc[ib]["x"], dfb.iloc[ib]["y"]]], np.float32).reshape(2, 1)
    p4d = cv2.triangulatePoints(Pa, Pb, pa, pb)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (p4d[:3, :] / p4d[3, :]).reshape(3)


def stage_triangulation():
    print_banner("STAGE 5 — TRIANGULATION")
    names = list(cfg.CAMERAS.keys())
    if len(names) < 2:
        print("Need >= 2 cameras.")
        return

    offsets = load_offsets()
    data = {}
    for n in names:
        try:
            data[n] = {"cp": load_calib_pose(n),
                       "tr": load_object_tracking(n),
                       "off": offsets.get(n, 0.0)}
        except Exception as e:
            print(f"{n}: {e}")

    usable = [n for n in names if n in data]
    if len(usable) < 2:
        print("Not enough complete cameras.")
        return

    ref = usable[0]
    t_ref = data[ref]["tr"]["time"].to_numpy()
    rows = []
    for t in t_ref:
        ests = []
        for i in range(len(usable)):
            for j in range(i + 1, len(usable)):
                a, b = usable[i], usable[j]
                pt = triangulate_pair(
                    data[a]["tr"], data[b]["tr"],
                    data[a]["off"], data[b]["off"],
                    data[a]["cp"]["P"], data[b]["cp"]["P"], t,
                )
                if pt is not None:
                    ests.append(pt)
        if not ests: continue
        ests = np.array(ests)
        point = ests[0] if len(ests) == 1 else np.median(ests, axis=0)
        in_front = True
        for n in usable:
            cp = data[n]["cp"]
            if (cp["R"] @ point.reshape(3, 1) + cp["t"])[2, 0] <= 0:
                in_front = False; break
        rows.append({"time_s": t, "X_m": point[0], "Y_m": point[1],
                     "Z_m": point[2],
                     "num_camera_pairs_used": len(ests),
                     "in_front_of_all_cameras": in_front})

    if not rows:
        print("No triangulated points produced.")
        return
    df = pd.DataFrame(rows)
    out = output_path("triangulation", "triangulated_3d_trajectory.csv")
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df)} points)")

    valid = df["in_front_of_all_cameras"].to_numpy()
    if valid.sum() > 1:
        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(df.loc[valid, "X_m"], df.loc[valid, "Y_m"], df.loc[valid, "Z_m"])
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.set_title("Reconstructed 3D trajectory")
        fig.tight_layout()
        fig.savefig(output_path("triangulation",
                                "triangulated_3d_trajectory_plot.png"),
                    dpi=200, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        axes[0].plot(df["time_s"], df["X_m"]); axes[0].set_ylabel("X (m)")
        axes[1].plot(df["time_s"], df["Y_m"]); axes[1].set_ylabel("Y (m)")
        axes[2].plot(df["time_s"], df["Z_m"]); axes[2].set_ylabel("Z (m)")
        axes[2].set_xlabel("Time (s)")
        fig.suptitle("Reconstructed position vs time")
        fig.tight_layout()
        fig.savefig(output_path("triangulation",
                                "triangulated_position_vs_time_plot.png"),
                    dpi=200, bbox_inches="tight")
        plt.close(fig)


# ============================================================================
# STAGE 6: QUALITY REPORT
# ============================================================================

def stage_quality_report():
    print_banner("STAGE 6 — QUALITY REPORT")
    traj_path = output_path("triangulation", "triangulated_3d_trajectory.csv")
    if not traj_path.exists():
        print("No triangulation output.")
        return
    traj = pd.read_csv(traj_path)
    rows = []
    for name in cfg.CAMERAS:
        try:
            cp = load_calib_pose(name)
            tr = load_object_tracking(name)
        except Exception as e:
            print(f"{name}: {e}")
            continue
        K, D = cp["K"], cp["distortion"]
        rvec, _ = cv2.Rodrigues(cp["R"])
        tvec = cp["t"]
        t_arr = tr["time"].to_numpy()
        errors = []
        for _, r in traj.iterrows():
            t_ref = r["time_s"]
            i = int(np.argmin(np.abs(t_arr - t_ref)))
            if abs(t_arr[i] - t_ref) > cfg.MAX_TIME_MATCH_DIFFERENCE_S:
                continue
            xo, yo = tr.iloc[i]["x"], tr.iloc[i]["y"]
            p3 = np.array([[r["X_m"], r["Y_m"], r["Z_m"]]], np.float64)
            proj, _ = cv2.projectPoints(p3, rvec, tvec, K, D)
            proj = proj.reshape(2)
            e = float(np.hypot(proj[0] - xo, proj[1] - yo))
            errors.append(e)
            rows.append({"camera": name, "time_s": t_ref,
                         "observed_x_px": xo, "observed_y_px": yo,
                         "projected_x_px": proj[0], "projected_y_px": proj[1],
                         "reprojection_error_px": e})
        if errors:
            rms = float(np.sqrt(np.mean(np.square(errors))))
            print(f"{name}: RMS = {rms:.3f} px (n={len(errors)})")

    if not rows:
        return
    detail = pd.DataFrame(rows)
    detail.to_csv(output_path("quality_report",
                              "reprojection_quality_per_observation.csv"),
                  index=False)
    summary = detail.groupby("camera")["reprojection_error_px"].agg(
        ["count", "mean", "median", "max"]).reset_index()
    lines = ["Reprojection quality summary", "=" * 30, ""]
    for _, r in summary.iterrows():
        lines.append(f"{r['camera']}: n={int(r['count'])}, "
                     f"mean={r['mean']:.3f}, median={r['median']:.3f}, "
                     f"max={r['max']:.3f} px")
    output_path("quality_report", "reprojection_quality_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


# ============================================================================
# RUN SUMMARY
# ============================================================================

def write_run_summary():
    out = cfg.PROJECT_ROOT / "outputs" / "pipeline_run_summary.txt"
    lines = ["Pipeline run summary", "=" * 30, "",
             f"Tracking method: {cfg.TRACKING_METHOD}", ""]
    if cfg.TRACKING_METHOD.lower() == "aruco":
        lines.append(f"Tracked ArUco marker ID: {cfg.OBJECT_ARUCO_MARKER_ID}")
    elif cfg.TRACKING_METHOD.lower() in ("colour", "color"):
        lines.append(f"Tracked colour: {cfg.OBJECT_COLOUR_NAME}")
    lines.append("")
    for folder in sorted((cfg.PROJECT_ROOT / "outputs").iterdir()):
        if folder.is_dir():
            lines.append(f"[{folder.name}]")
            for f in sorted(folder.iterdir()):
                if f.is_file():
                    lines.append(f"  {f.name}")
            lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRun summary: {out}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print_banner("MULTI-CAMERA 3D TRACKING PIPELINE — START")
    check_dependencies()
    create_folder_skeleton()

    stages = [
        (cfg.RUN_INTRINSIC_CALIBRATION, stage_intrinsic_calibration),
        (cfg.RUN_ENVIRONMENT_POSE,      stage_environment_pose),
        (cfg.RUN_SYNCHRONISATION,       stage_synchronisation),
        (cfg.RUN_OBJECT_TRACKING,       stage_object_tracking),
        (cfg.RUN_TRIANGULATION,         stage_triangulation),
        (cfg.RUN_QUALITY_REPORT,        stage_quality_report),
    ]
    for enabled, func in stages:
        if not enabled:
            print(f"\n[skipped] {func.__name__}")
            continue
        try:
            func()
        except Exception:
            print(f"\nStage {func.__name__} failed:")
            traceback.print_exc()

    write_run_summary()
    print_banner("PIPELINE — FINISHED")
    
if __name__ == "__main__":
    main()   
