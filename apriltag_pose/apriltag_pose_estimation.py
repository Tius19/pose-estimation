import os

import cv2
import numpy as np

# Set up the AprilTag 36h11 detector with refined corner detection
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
parameters = cv2.aruco.DetectorParameters()
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

# Link each tag ID to the object it is attached to
objects = {
    1: "Clipboard",
    2: "Clipboard",
    3: "Plastic container",
    4: "Plastic container",
    5: "Plastic container",
    6: "Plastic container",
    7: "Plastic container",
    8: "Plastic container",
    9: "Binder",
    10: "Binder",
    11: "Binder"
}

# Printed size of each tag's black square, in metres
MARKER_LENGTHS = {
    1: 0.100,
    2: 0.100,
    3: 0.060,
    4: 0.060,
    5: 0.060,
    6: 0.060,
    7: 0.100,
    8: 0.100,
    9: 0.100,
    10: 0.100,
    11: 0.060
}

# Real-world size of each object (width, depth, height) in metres
CLIPBOARD_WIDTH = 0.222
CLIPBOARD_DEPTH = 0.015
CLIPBOARD_HEIGHT = 0.360

CONTAINER_WIDTH = 0.185
CONTAINER_DEPTH = 0.185
CONTAINER_HEIGHT = 0.110

BINDER_WIDTH = 0.280
BINDER_DEPTH = 0.060
BINDER_HEIGHT = 0.318


# Work out the 3D corners of a tag, measured from the object's centre
def marker_corners(center, right, up, length):
    center = np.array(center, dtype=np.float32)
    right = np.array(right, dtype=np.float32) * (length / 2)
    up = np.array(up, dtype=np.float32) * (length / 2)

    return np.array([
        center - right + up,
        center + right + up,
        center + right - up,
        center - right - up
    ], dtype=np.float32)


# Corners of a tag around its own centre, in the order the detector returns them
def square_points(length):
    return np.array([
        [-length/2, length/2, 0],
        [length/2, length/2, 0],
        [length/2, -length/2, 0],
        [-length/2, -length/2, 0]
    ], dtype=np.float32)


# How far (in pixels) the predicted corners land from the detected ones
def reprojection_error(points_3d, points_2d, rvec, tvec, K, dist):
    projected, _ = cv2.projectPoints(points_3d, rvec, tvec, K, dist)
    diff = projected.reshape(-1, 2) - points_2d.reshape(-1, 2)
    return float(np.sqrt((diff ** 2).sum(axis=1).mean()))


# Find the object's pose when only one tag is visible
def single_marker_pose(marker_id, image_points, K, dist):
    L = MARKER_LENGTHS[marker_id]
    points = marker_points[marker_id]

    success, marker_rvec, marker_tvec = cv2.solvePnP(
        square_points(L), image_points, K, dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)

    if success:
        center = points.mean(axis=0).reshape(3, 1)

        right = (points[1] - points[0]) / L
        up = (points[0] - points[3]) / L
        normal = np.cross(right, up)

        marker_rotation = np.column_stack((right, up, normal))
        camera_rotation, _ = cv2.Rodrigues(marker_rvec)

        object_rotation = camera_rotation @ marker_rotation.T
        object_translation = marker_tvec - object_rotation @ center

        object_rvec, _ = cv2.Rodrigues(object_rotation)

        # Keep this answer only if it lines up with the tag in the image
        if reprojection_error(points, image_points, object_rvec, object_translation, K, dist) < 3.0:
            return True, object_rvec, object_translation

    # Otherwise solve again with the general PnP method
    return cv2.solvePnP(points, image_points, K, dist, flags=cv2.SOLVEPNP_SQPNP)


# Combine every visible tag on an object into one pose
def object_pose(group, K, dist):
    # One tag uses the square-tag solver, several tags are solved together using all corners
    if len(group["ids"]) == 1:
        success, rvec, tvec = single_marker_pose(group["ids"][0], group["image_points"][0], K, dist)
        points_3d = group["object_points"][0]
        points_2d = group["image_points"][0]
    else:
        points_3d = np.concatenate(group["object_points"])
        points_2d = np.concatenate(group["image_points"])

        success, rvec, tvec = cv2.solvePnP(points_3d, points_2d, K, dist, flags=cv2.SOLVEPNP_SQPNP)

    if not success:
        return False, None, None, None

    # Fine-tune the pose, then check how closely it matches the image
    rvec, tvec = cv2.solvePnPRefineLM(points_3d, points_2d, K, dist, rvec, tvec)
    error = reprojection_error(points_3d, points_2d, rvec, tvec, K, dist)

    return True, rvec, tvec, error


# Where each tag sits on its object and which way it faces
marker_points = {
    # Clipboard
    1: marker_corners((0, -CLIPBOARD_DEPTH/2, 0), (1, 0, 0), (0, 0, 1), MARKER_LENGTHS[1]),
    2: marker_corners((0, CLIPBOARD_DEPTH/2, 0), (1, 0, 0), (0, 0, -1), MARKER_LENGTHS[2]),

    # Plastic container
    3: marker_corners((0, -CONTAINER_DEPTH/2, 0), (1, 0, 0), (0, 0, 1), MARKER_LENGTHS[3]),
    4: marker_corners((0, CONTAINER_DEPTH/2, 0), (-1, 0, 0), (0, 0, 1), MARKER_LENGTHS[4]),
    5: marker_corners((-CONTAINER_WIDTH/2, 0, 0), (0, -1, 0), (0, 0, 1), MARKER_LENGTHS[5]),
    6: marker_corners((CONTAINER_WIDTH/2, 0, 0), (0, 1, 0), (0, 0, 1), MARKER_LENGTHS[6]),
    7: marker_corners((0, 0, CONTAINER_HEIGHT/2), (1, 0, 0), (0, 1, 0), MARKER_LENGTHS[7]),
    8: marker_corners((0, 0, -CONTAINER_HEIGHT/2), (1, 0, 0), (0, -1, 0), MARKER_LENGTHS[8]),

    # Binder
    9: marker_corners((0, -BINDER_DEPTH/2, 0), (1, 0, 0), (0, 0, 1), MARKER_LENGTHS[9]),
    10: marker_corners((0, BINDER_DEPTH/2, 0), (-1, 0, 0), (0, 0, 1), MARKER_LENGTHS[10]),
    11: marker_corners((-BINDER_WIDTH/2, 0, 0), (0, -1, 0), (0, 0, 1), MARKER_LENGTHS[11])
}


if __name__ == "__main__":
    # Read the camera calibration (camera matrix and lens distortion)
    CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_calibration_new.npz")

    if not os.path.isfile(CALIBRATION_FILE):
        raise RuntimeError(f"Calibration file not found: {CALIBRATION_FILE} (run camera_calibration.py first)")

    data = np.load(CALIBRATION_FILE)
    K = data["camera_matrix"]
    dist = data["dist_coeffs"]
    calibrated_size = tuple(int(v) for v in data["image_size"]) if "image_size" in data.files else None

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    size_checked = False

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # The calibration only fits frames of the same size it was made with
        if not size_checked:
            frame_size = (frame.shape[1], frame.shape[0])
            if calibrated_size and frame_size != calibrated_size:
                print(f"Warning: calibration is for {calibrated_size[0]} x {calibrated_size[1]} "
                      f"but the camera gives {frame_size[0]} x {frame_size[1]}, positions will be wrong")
            size_checked = True

        # Find the tags in the frame and get their IDs and corner pixels
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detector.detectMarkers(gray)

        # Sort the detected tags into one group per object
        groups = {}

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            for marker_id, pts in zip(ids.flatten(), corners):
                marker_id = int(marker_id)

                if marker_id not in objects:
                    continue

                name = objects[marker_id]

                if name not in groups:
                    groups[name] = {"ids": [], "object_points": [], "image_points": []}

                groups[name]["ids"].append(marker_id)
                groups[name]["object_points"].append(marker_points[marker_id])
                groups[name]["image_points"].append(pts.reshape(4, 2).astype(np.float32))

        # Work out a single pose for every object that was seen
        for i, (name, group) in enumerate(groups.items()):
            success, rvec, tvec, error = object_pose(group, K, dist)

            if not success:
                continue

            # Draw the object's axes and write its position on screen
            cv2.drawFrameAxes(frame, K, dist, rvec, tvec, 0.06)

            x, y, z = tvec.flatten()

            # Green text means a good fit, red means the tag layout needs checking
            colour = (0, 255, 0) if error < 3.0 else (0, 0, 255)

            cv2.putText(frame, f"{name}: X={x:.3f} Y={y:.3f} Z={z:.3f} m", (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

        cv2.imshow("AprilTag Detection - press q", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
