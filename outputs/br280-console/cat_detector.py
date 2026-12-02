"""Pattern detection with the course's beetle_obj.onnx model."""
import threading
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / 'beetle_obj.onnx'
LOCK = threading.Lock()
NET = None
CAT_INDEX = 3  # Course class order: apple, clock, banana, cat, bird.
PATTERN_INDICES = {'cat': CAT_INDEX, 'bird': 4}
THRESHOLD = 0.5


def decode(prediction, scale, left, top, width, height, class_index=CAT_INDEX):
    rows = np.asarray(prediction, dtype=float).reshape(-1, 10)
    categories = np.argmax(rows[:, 5:], axis=1)
    scores = rows[:, 4] * rows[:, 5 + class_index]
    valid = rows[(categories == class_index) & (scores >= THRESHOLD)]
    scores = scores[(categories == class_index) & (scores >= THRESHOLD)]
    boxes, confidences = [], []
    for row, score in zip(valid, scores):
        cx, cy, bw, bh = row[:4]
        x1 = max(0, min(width, (cx - bw / 2 - left) / scale))
        y1 = max(0, min(height, (cy - bh / 2 - top) / scale))
        x2 = max(0, min(width, (cx + bw / 2 - left) / scale))
        y2 = max(0, min(height, (cy + bh / 2 - top) / scale))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))])
        confidences.append(float(score))
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, confidences, THRESHOLD, 0.45)
    indices = np.asarray(keep).reshape(-1) if len(keep) else []
    return sorted([{'box': tuple(boxes[int(i)]), 'score': confidences[int(i)]} for i in indices],
                  key=lambda item: item['score'], reverse=True)


def detect_pattern(image, pattern):
    global NET
    if pattern not in PATTERN_INDICES:
        raise ValueError('unsupported pattern')
    height, width = image.shape[:2]
    scale = min(128.0 / width, 128.0 / height)
    resized = cv2.resize(image, (int(round(width * scale)), int(round(height * scale))))
    left = (128 - resized.shape[1]) // 2
    top = (128 - resized.shape[0]) // 2
    canvas = np.zeros((128, 128, 3), dtype=np.uint8)
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (128, 128), swapRB=True, crop=False)
    with LOCK:
        if NET is None:
            # Python can open Unicode paths on Windows even when OpenCV cannot.
            NET = cv2.dnn.readNetFromONNX(np.frombuffer(MODEL.read_bytes(), dtype=np.uint8))
        NET.setInput(blob)
        outputs = NET.forward(NET.getUnconnectedOutLayersNames())
    decoded = [out for out in outputs if out.ndim == 3 and out.shape[-1] == 10]
    if len(decoded) != 1:
        raise RuntimeError('图案模型输出格式不符合预期')
    return decode(decoded[0], scale, left, top, width, height, PATTERN_INDICES[pattern])
