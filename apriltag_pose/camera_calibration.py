import os

import cv2
import numpy as np

# Chessboards this script can recognise, counted by inner corners, biggest board first
BOARD_SIZES = [(10, 7), (9, 6)]

# Real width of one chessboard square in metres, and the fewest views needed
SQUARE_SIZE = 0.025
MIN_VIEWS = 15

# Calibration file goes in the same folder as the pose estimation script
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_calibration_new.npz")

# Stopping rule for the sub-pixel corner search
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


# Build the 3D grid of board corners, the board lies flat so Z stays at 0
def board_points(pattern):
    points = np.zeros((pattern[0] * pattern[1], 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    return points * SQUARE_SIZE


# Look for a known board in the image and refine where its corners are
def find_corners(gray, pattern=None):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    sizes = [pattern] if pattern else BOARD_SIZES

    for size in sizes:
        found, corners = cv2.findChessboardCorners(gray, size, flags)

        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return True, corners, size

    return False, None, None


# Compute the camera matrix and lens distortion and write them to the file
def calibrate(object_points, image_points, image_size):
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None)

    # Check each view on its own so a poor one can be found and replaced
    view_errors = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        diff = projected.reshape(-1, 2) - img.reshape(-1, 2)
        view_errors.append(float(np.sqrt((diff ** 2).sum(axis=1).mean())))

    np.savez(OUTPUT_FILE,
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             image_size=np.array(image_size))

    return rms, camera_matrix, dist_coeffs, view_errors


if __name__ == "__main__":
    # Corner lists filled up with every view that is kept
    object_points = []
    image_points = []
    image_size = None

    # The board size gets fixed by the first view that is kept
    pattern = None

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam: try camera index 1")

    print("SPACE = keep this view (only when the corners are drawn), R = start again, Q = finish and calibrate")
    print(f"Collect at least {MIN_VIEWS} views: near, far, tilted, and in every part of the frame")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Search the current frame for the board
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]
        found, corners, size = find_corners(gray, pattern)

        display = frame.copy()

        if found:
            cv2.drawChessboardCorners(display, size, corners, found)

        # Pink dots show where earlier views were taken
        for saved in image_points:
            centre = saved.reshape(-1, 2).mean(axis=0).astype(int)
            cv2.circle(display, tuple(centre), 6, (255, 0, 255), -1)

        # Status line is green while a board is visible and red when it is not
        colour = (0, 255, 0) if found else (0, 0, 255)
        status = f"board {size[0]} x {size[1]} found" if found else "no board"
        cv2.putText(display, f"Views: {len(image_points)}/{MIN_VIEWS}  {status}  | SPACE / R / Q",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        cv2.imshow("Camera calibration", display)
        key = cv2.waitKey(1) & 0xFF

        # SPACE keeps the view, R clears everything, Q stops collecting
        if key == ord(" ") and found:
            if pattern is None:
                pattern = size
                print(f"Board detected: {pattern[0]} x {pattern[1]} inner corners "
                      f"({pattern[0] + 1} x {pattern[1] + 1} squares), using this board from now on")

            object_points.append(board_points(pattern))
            image_points.append(corners.copy())
            print(f"Kept view {len(image_points)}")
        elif key == ord("r"):
            object_points, image_points, pattern = [], [], None
            print("Started again: all views cleared, board size will be detected again")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Stop here if there are not enough views to calibrate with
    if image_size is None or len(image_points) < MIN_VIEWS:
        raise RuntimeError(f"Only {len(image_points)} views kept, at least {MIN_VIEWS} are needed. Try again.")

    # Calibrate and show the results
    rms, camera_matrix, dist_coeffs, view_errors = calibrate(object_points, image_points, image_size)

    print("\nCamera matrix K:\n", camera_matrix)
    print("Distortion coefficients:\n", dist_coeffs.ravel())
    print(f"Board used: {pattern[0]} x {pattern[1]} inner corners")
    print(f"Image size: {image_size[0]} x {image_size[1]}")
    print(f"RMS reprojection error: {rms:.3f} pixels (below 0.5 is good, below 1.0 is acceptable)")

    worst = int(np.argmax(view_errors))
    print(f"Worst view: number {worst + 1} with {view_errors[worst]:.3f} pixels")
    print(f"Saved {OUTPUT_FILE}")
