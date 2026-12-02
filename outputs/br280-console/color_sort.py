"""Color inventory and approximate same-color grouping for BR280 frames."""

import cv2
import numpy as np
from tabletop import tabletop_mask

COLORS = ('red', 'yellow', 'green', 'blue', 'purple')


def color_objects(image, include_clipped=False, table_only=False, *, full_frame=False):
    """Return separate visible color components without moving the robot."""
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    table_mask, unused_line = tabletop_mask(image) if table_only else (None, None)
    ranges = {
        'red': ((0, 120, 120), (10, 255, 255)),
        'yellow': ((20, 93, 40), (34, 255, 255)),
        'green': ((35, 100, 40), (89, 255, 255)),
        'blue': ((90, 90, 100), (120, 255, 255)),
        'purple': ((125, 35, 40), (169, 255, 255)),
    }
    objects = []
    for color in COLORS:
        low, high = ranges[color]
        mask = cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        if color == 'red':
            mask |= cv2.inRange(hsv, np.array([170, 120, 120], np.uint8), np.array([179, 255, 255], np.uint8))
        # The robot base and its colored reflections occupy the left side in
        # the course's high observation pose; the tabletop is to its right.
        left_crop = int(width * (.30 if color == 'red' else .46))
        if table_mask is not None:
            mask = cv2.bitwise_and(mask, table_mask)
        elif not full_frame:
            mask[:, :left_crop] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if area < width * height * .0011 or w < 12 or h < 12:
                continue
            if ((table_mask is None and not full_frame and x <= left_crop + 2) or
                    (not include_clipped and (y <= 2 or x + w >= width - 2 or y + h >= height - 2))):
                continue
            objects.append({'color': color, 'box': [int(x), int(y), int(w), int(h)],
                            'center': [float(x + w / 2.0), float(y + h / 2.0)],
                            'area': float(area),
                            'rotated_size_px': [float(v) for v in cv2.minAreaRect(contour)[1]]})
    return sorted(objects, key=lambda item: (item['color'], item['center'][1], item['center'][0]))


def grouping_candidates(objects):
    """List same-color components to group, anchored at one existing cube."""
    groups = {}
    for obj in objects:
        groups.setdefault(obj['color'], []).append(obj)
    return {color: items for color, items in groups.items() if len(items) >= 2}


def visible_anchor(image, color):
    """Find a separate same-color cube left of the camera's held-cube area."""
    candidates = []
    for obj in color_objects(image):
        x, y, w, h = obj['box']
        if obj['color'] != color or x + w > 440 or min(w, h) < 25:
            continue
        if not .5 <= w / float(h) <= 2.0:
            continue
        distance = np.linalg.norm(np.array(obj['center']) - np.array([375., 240.]))
        candidates.append((distance, -obj['area'], obj))
    return min(candidates, key=lambda item: (item[0], item[1]))[2] if candidates else None


def plan_group_move(image, xy, jacobian, reference, jaw_boxes):
    """Plan one move beside an existing cube; pixel mapping is approximate."""
    objects = color_objects(image)
    groups = grouping_candidates(objects)
    if len(jaw_boxes) != 2:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 140], np.uint8), np.array([179, 65, 255], np.uint8))
    base_clear = cv2.erode(white, np.ones((65, 65), np.uint8))
    # The gap between the jaws can contain clear tabletop; the white mask
    # still excludes the jaws themselves.
    right = min(image.shape[1] - 35, min(b[0] for b in jaw_boxes) + 30)
    for color in COLORS:
        if color not in groups:
            continue
        # Move the most visible component; use another as the stationary anchor.
        ranked = sorted(groups[color], key=lambda o: o['area'], reverse=True)
        pairs = []
        for source in ranked:
            for anchor in ranked:
                if source is anchor:
                    continue
                separation = np.linalg.solve(jacobian, np.array(source['center']) - np.array(anchor['center']))
                if np.linalg.norm(separation) > 32:
                    pairs.append((source, anchor))
        if not pairs:
            continue  # Approximately one cube width apart: already grouped.
        source, anchor = pairs[0]
        clear = base_clear.copy()
        # The source will have been lifted before the placement happens.
        for obj in objects:
            if obj is source:
                continue
            x, y, w, h = obj['box']
            cv2.rectangle(clear, (max(0, x-70), max(0, y-70)),
                          (min(image.shape[1]-1, x+w+70), min(image.shape[0]-1, y+h+70)), 0, -1)
        ax, ay = anchor['center']
        candidates = []
        for y in range(35, image.shape[0] - 35, 5):
            for x in range(int(image.shape[1] * .46) + 30, right, 5):
                if not clear[y, x]:
                    continue
                distance = float(np.hypot(x - ax, y - ay))
                if 65 <= distance <= 180:
                    candidates.append((distance, y, x))
        if not candidates:
            continue
        _, y, x = min(candidates)
        source_offset = np.linalg.solve(jacobian, reference - np.array(source['center']))
        drop_offset = np.linalg.solve(jacobian, reference - np.array([x, y]))
        return {'color': color, 'source': source, 'anchor': anchor, 'drop_pixel': [x, y],
                'source_xy': (np.array(xy) + source_offset).tolist(),
                'drop_xy': (np.array(xy) + drop_offset).tolist(), 'objects': objects}
    return None
