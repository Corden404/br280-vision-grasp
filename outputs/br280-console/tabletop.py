"""Estimate the visible white tabletop from the wrist-camera image."""
import cv2
import numpy as np


def tabletop_mask(image):
    """Return (mask, line); an unseen boundary means the full frame is tabletop.

    The camera stream is in the course's usual 180-degree-flipped orientation.
    A valid line has a pale tabletop predominantly to its right.  When the
    edge is not visible, use every pixel instead of a fixed left-side crop.
    Only invalid input returns (None, None).
    """
    if image is None or len(image.shape) != 3:
        return None, None
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pale = ((hsv[:, :, 1] < 70) & (hsv[:, :, 2] > 145)).astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 100)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=55,
                            minLineLength=max(60, height // 5), maxLineGap=25)
    candidates = []
    for line in ([] if lines is None else lines[:, 0]):
        x1, y1, x2, y2 = (int(v) for v in line)
        dx, dy = x2 - x1, y2 - y1
        if abs(dy) < height * .20 or abs(dx) > abs(dy) * .24:
            continue
        ys = np.arange(max(0, min(y1, y2)), min(height, max(y1, y2)), 4)
        if len(ys) == 0:
            continue
        xs = np.rint(x1 + (ys - y1) * dx / float(dy)).astype(int)
        offset = max(8, int(width * .031))
        left = pale[ys, np.clip(xs - offset, 0, width - 1)]
        right = pale[ys, np.clip(xs + offset, 0, width - 1)]
        contrast = float(np.mean(right - left))
        if contrast >= .55 and float(np.mean(right)) >= .60:
            candidates.append((abs(dy) * contrast, x1, y1, dx / float(dy)))
    if not candidates:
        return np.full((height, width), 255, dtype=np.uint8), None
    unused, x1, y1, slope = max(candidates)
    rows = np.arange(height, dtype=np.float32)
    boundary = np.clip(x1 + (rows - y1) * slope, 0, width - 1)
    mask = (np.arange(width)[None, :] >= boundary[:, None]).astype(np.uint8) * 255
    return mask, [float(boundary[0]), float(boundary[-1])]
