import os

import cv2
import numpy as np

# ---- Settings shared with the detection / pose code -------------------------
DICTIONARY = cv2.aruco.DICT_APRILTAG_36h11
TAG_IDS = [0, 1, 2]
TAG_SIZE_MM = 50          # black-square side length when printed
# -----------------------------------------------------------------------------

DPI = 300
MM_PER_INCH = 25.4
OUT_DIR = "tags"


def mm_to_px(mm: float) -> int:
    """Convert millimetres to pixels at the print DPI."""
    return int(round(mm / MM_PER_INCH * DPI))


def make_tag(dictionary, tag_id: int, side_px: int, border_px: int) -> np.ndarray:
    """Draw one tag and pad it with a white border (needed for detection)."""
    tag = cv2.aruco.generateImageMarker(dictionary, tag_id, side_px)
    return cv2.copyMakeBorder(tag, border_px, border_px, border_px, border_px,
                              cv2.BORDER_CONSTANT, value=255)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)

    side_px = mm_to_px(TAG_SIZE_MM)
    border_px = mm_to_px(10)  # 10 mm white margin around each tag

    tags = []
    for tag_id in TAG_IDS:
        img = make_tag(dictionary, tag_id, side_px, border_px)
        label = f"tag36h11  ID {tag_id}  ({TAG_SIZE_MM} mm)"
        cv2.putText(img, label, (border_px, img.shape[0] - border_px // 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUT_DIR, f"tag36h11_id{tag_id}.png"), img)
        tags.append(img)

    # A4 print sheet: tags stacked vertically, centred
    sheet = np.full((mm_to_px(297), mm_to_px(210)), 255, dtype=np.uint8)
    y = mm_to_px(15)
    for img in tags:
        h, w = img.shape
        x = (sheet.shape[1] - w) // 2
        sheet[y:y + h, x:x + w] = img
        y += h + mm_to_px(5)
    cv2.imwrite(os.path.join(OUT_DIR, "tags_A4_print.png"), sheet,
                [cv2.IMWRITE_PNG_COMPRESSION, 9])

    # Sanity check: make sure every tag is detected with the right ID
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    _, ids, _ = detector.detectMarkers(sheet)
    found = sorted(ids.flatten().tolist()) if ids is not None else []
    print(f"Saved tags {TAG_IDS} to ./{OUT_DIR}/  -  detected on sheet: {found}")


if __name__ == "__main__":
    main()
