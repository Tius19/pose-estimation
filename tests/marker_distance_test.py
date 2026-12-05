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

# Define the marker corners in metres, centred at the marker origin (Z = 0)
MARKER_LENGTH = 0.096
L = MARKER_LENGTH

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

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        for marker_id, pts in zip(ids.flatten(), corners):
            marker_id = int(marker_id)

            if marker_id in objects:
                center = pts.reshape(4, 2).mean(axis=0)

                cv2.putText(frame, f"{objects[marker_id]} (ID {marker_id})", (int(center[0]), int(center[1]) - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)

                # Estimate the marker's 3D position and orientation using PnP
                image_points = pts.reshape(4, 2).astype(np.float32)

                success, rvec, tvec = cv2.solvePnP(object_points, image_points, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)

                if success:
                    # Draw the coordinate axes and display the 3D position
                    cv2.drawFrameAxes(frame, K, dist, rvec, tvec, L/2)

                    xyz = tvec.ravel()
                    distance = np.linalg.norm(tvec)
                    cv2.putText(frame, f"X={xyz[0]:.2f} Y={xyz[1]:.2f} Z={xyz[2]:.2f} m", (int(center[0]), int(center[1]) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
                    print(f"ID {marker_id} | Marker Z: {xyz[2]:.3f} m | Marker distance: {distance:.3f} m")

    cv2.imshow("ArUco Detection - press q", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()