import cv2
import numpy as np

# Initialise the ArUco detector using the 4x4_50 dictionary
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

# Map marker IDs to their respective objects
objects = {
    1: "Carton",
    2: "Carton",
    3: "Carton",
    4: "Carton",
    5: "Carton",
    6: "Carton",
    7: "Laptop",
    8: "Laptop"
}

MARKER_LENGTH = 0.096
L = MARKER_LENGTH

# Define the physical dimensions of each object in metres
BOX_WIDTH = 0.315
BOX_DEPTH = 0.195
BOX_HEIGHT = 0.120

LAPTOP_WIDTH = 0.380
LAPTOP_DEPTH = 0.260
LAPTOP_HEIGHT = 0.020

# Calculate marker corners relative to the object's centre
def marker_corners(center, right, up):
    center = np.array(center, dtype=np.float32)
    right = np.array(right, dtype=np.float32) * (L / 2)
    up = np.array(up, dtype=np.float32) * (L / 2)

    return np.array([
        center - right + up,
        center + right + up,
        center + right - up,
        center - right - up
    ], dtype=np.float32)

# Estimate the object's pose from a single visible marker
def single_marker_pose(marker_id, image_points, K, dist):
    success, marker_rvec, marker_tvec = cv2.solvePnP(
        object_points, image_points, K, dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)

    if not success:
        return False, None, None, None
    
    points = marker_points[marker_id]
    center = points.mean(axis=0).reshape(3, 1)

    right = (points[1] - points[0]) / L
    up = (points[0] - points[3]) / L
    normal = np.cross(right, up)

    marker_rotation = np.column_stack((right, up, normal))
    camera_rotation, _ = cv2.Rodrigues(marker_rvec)

    object_rotation = camera_rotation @ marker_rotation.T
    object_translation = marker_tvec - object_rotation @ center

    object_rvec, _ = cv2.Rodrigues(object_rotation)

    return True, object_rvec, object_translation, marker_tvec

# Define each marker's position and orientation on its object
marker_points = {
    1: marker_corners((0, -BOX_DEPTH/2, 0), (1, 0, 0), (0, 0, 1)),
    2: marker_corners((0, BOX_DEPTH/2, 0), (-1, 0, 0), (0, 0, 1)),
    3: marker_corners((-BOX_WIDTH/2, 0, 0), (0, -1, 0), (0, 0, 1)),
    4: marker_corners((BOX_WIDTH/2, 0, 0), (0, 1, 0), (0, 0, 1)),
    5: marker_corners((0, 0, BOX_HEIGHT/2), (1, 0, 0), (0, 1, 0)),
    6: marker_corners((0, 0, -BOX_HEIGHT/2), (1, 0, 0), (0, -1, 0)),

    7: marker_corners((0, 0, LAPTOP_HEIGHT/2), (1, 0, 0), (0, 1, 0)),
    8: marker_corners((0, 0, -LAPTOP_HEIGHT/2), (1, 0, 0), (0, -1, 0))
}

object_points = np.array([
    [-L/2, L/2, 0],
    [L/2, L/2, 0],
    [L/2, -L/2, 0],
    [-L/2, -L/2, 0]
], dtype=np.float32)

# Load the camera matrix and distortion coefficients from calibration
data = np.load("camera_calibration_new.npz")
K = data["camera_matrix"]
dist = data["dist_coeffs"]

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    # Detect markers and retrieve their IDs and image corner coordinates
    corners, ids, rejected = detector.detectMarkers(frame)

    # Group detected marker corners by physical object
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

    # Estimate one pose for each detected physical object
    for i, (name, group) in enumerate(groups.items()):
        
        # Use square-marker PnP for one marker and general PnP for multiple markers
        if len(group["ids"]) == 1:
            success, rvec, tvec, marker_tvec = single_marker_pose(group["ids"][0], group["image_points"][0], K, dist)
        else:
            points_3d = np.concatenate(group["object_points"])
            points_2d = np.concatenate(group["image_points"])

            success, rvec, tvec = cv2.solvePnP(points_3d, points_2d, K, dist, flags=cv2.SOLVEPNP_SQPNP)

        if not success:
            continue

        # Draw one coordinate frame and position for each object
        cv2.drawFrameAxes(frame, K, dist, rvec, tvec, 0.06)

        x, y, z = tvec.flatten()
        object_distance = np.linalg.norm(tvec)

        cv2.putText(frame, f"{name}: X={x:.3f} Y={y:.3f} Z={z:.3f} m", (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if len(group["ids"]) == 1:
            marker_distance = np.linalg.norm(marker_tvec)

            print(
                f"ID {group['ids'][0]} | "
                f"Marker Z: {marker_tvec[2, 0]:.3f} m | "
                f"Marker distance: {marker_distance:.3f} m | "
                f"Object Z: {z:.3f} m | "
                f"Object distance: {object_distance:.3f} m"
            )

    cv2.imshow("ArUco Detection - press q", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()