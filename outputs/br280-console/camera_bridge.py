# -*- coding: utf-8 -*-
# Runs on the robot with Python 2.7. Binary stdout contains length-prefixed JPEGs.
import cv2
import numpy as np
import os
import re
import struct
import sys
import time


TARGETS = ('red', 'yellow', 'green', 'blue', 'purple', 'cat', 'bird')


def find_candidates(image, color='cat'):
    """Identify visible dark jaw candidates and colored pixels, not a grasp pose."""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    jaw_mask = cv2.inRange(hsv, np.array([0, 0, 0], np.uint8), np.array([179, 80, 100], np.uint8))
    jaw_mask[:int(.05 * h), :] = 0
    jaw_mask[int(.95 * h):, :] = 0
    jaw_mask[:, :int(.625 * w)] = 0
    contours = cv2.findContours(jaw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    jaws = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if area >= .0026 * w * h and .047 * w <= bw <= .25 * w and .017 * h <= bh <= .2 * h and bw >= 1.2 * bh:
            jaws.append((area, (x, y, bw, bh)))
    jaws.sort(reverse=True)
    if len(jaws) != 2:
        jaw_boxes = []
    else:
        jaw_boxes = sorted([item[1] for item in jaws], key=lambda box: box[1])
        a, b = jaw_boxes
        if (b[1] - (a[1] + a[3]) < 8 or abs((a[0] + a[2]/2.0) - (b[0] + b[2]/2.0)) > .125 * w):
            jaw_boxes = []
    if color in ('cat', 'bird'):
        from cat_detector import detect_pattern
        patterns = detect_pattern(image, color)
        box = patterns[0]['box'] if patterns else None
        return {'jaw_boxes': jaw_boxes, 'target_box': box, 'target_candidates': len(patterns),
                'marker_box': box, 'marker_candidates': len(patterns),
                'target_score': patterns[0]['score'] if patterns else None}
    if color == 'green':
        lower, upper = [35, 100, 40], [90, 255, 255]
    elif color == 'yellow':
        lower, upper = [26, 150, 60], [45, 255, 255]
    elif color == 'purple':
        lower, upper = [125, 35, 40], [175, 255, 255]
    elif color == 'blue':
        lower, upper = [90, 43, 46], [110, 255, 255]
    elif color == 'red':
        lower, upper = [0, 120, 120], [10, 255, 255]
    else:
        raise ValueError('unsupported target color')
    mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    if color == 'red':
        mask |= cv2.inRange(hsv, np.array([170, 120, 120], np.uint8), np.array([179, 255, 255], np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        # A side face may appear as a narrow strip next to a large top marker.
        if area >= .0011 * w * h and bw >= .012 * w and bh >= .03 * h:
            candidates.append((area, (x, y, bw, bh)))
    candidates.sort(reverse=True)
    # Pick the largest colored component; other colored regions need not hide it.
    target_box = candidates[0][1] if candidates else None
    marker_boxes = []
    if target_box:
        px, py, pw, ph = target_box
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, dark = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY_INV)
        contours = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, bw, bh = cv2.boundingRect(contour)
            polygon = cv2.approxPolyDP(contour, .03 * cv2.arcLength(contour, True), True)
            if (area < 700 or len(polygon) != 4 or min(bw, bh) < 30 or max(bw, bh) > 180
                    or not .72 <= bw / float(bh) <= 1.38 or area < bw * bh * .48):
                continue
            dx = max(x - (px + pw), px - (x + bw), 0)
            dy = max(y - (py + ph), py - (y + bh), 0)
            if dx <= .25 * max(bw, bh) and dy <= .25 * max(bw, bh):
                marker_boxes.append((x, y, bw, bh))
    marker_box = marker_boxes[0] if len(marker_boxes) == 1 else None
    return {'jaw_boxes': jaw_boxes, 'target_box': target_box, 'target_candidates': len(candidates),
            'marker_box': marker_box, 'marker_candidates': len(marker_boxes)}


def annotate(image, color='cat'):
    found = find_candidates(image, color)
    out = image.copy()
    h, w = image.shape[:2]
    jaws = found['jaw_boxes']
    if jaws:
        for x, y, bw, bh in jaws:
            cv2.rectangle(out, (x, y), (x+bw, y+bh), (255, 200, 0), 2)
        # Dashed extensions of candidate inner edges, in the image plane only.
        upper = jaws[0][1] + jaws[0][3]
        lower = jaws[1][1]
        for yy in (upper, lower):
            for xx in range(0, w, 20):
                cv2.line(out, (xx, yy), (min(xx+10, w-1), yy), (255, 200, 0), 1)
        cv2.putText(out, 'JAW CANDIDATES', (8, min(h-12, upper-8)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 200, 0), 1, cv2.LINE_AA)
    else:
        cv2.putText(out, 'JAWS NOT CONFIRMED', (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 165, 255), 1, cv2.LINE_AA)
    box = found['target_box']
    if box:
        x, y, bw, bh = box
        cv2.rectangle(out, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        label = color.upper()
        if found.get('target_score') is not None:
            label += ' %.2f' % found['target_score']
        cv2.putText(out, label, (x, max(14, y-6)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1, cv2.LINE_AA)
    else:
        cv2.putText(out, color.upper() + ' NOT CONFIRMED', (8, 45), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 165, 255), 1, cv2.LINE_AA)
    marker = found['marker_box']
    if box:
        bx, by, bw, bh = box
        clipped = bx <= 2 or by <= 2 or bx + bw >= w - 2 or by + bh >= h - 2
        if clipped or (min(bw, bh) >= 40 and .55 <= bw / float(bh) <= 1.8):
            marker = box
    if marker:
        x, y, bw, bh = marker
        cx, cy = x + bw // 2, y + bh // 2
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (255, 0, 255), 2)
        cv2.drawMarker(out, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, 'TARGET %d,%d' % (cx, cy), (max(0, x-120), min(h-8, y+bh+18)),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 0, 255), 1, cv2.LINE_AA)
        if (w, h) == (640, 480):
            # Image-only reference recorded when the user indicated alignment.
            # It is meaningful only for the recorded height, pose and setup.
            refx, refy = 459, 240
            cv2.drawMarker(out, (refx, refy), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.line(out, (refx, refy), (cx, cy), (255, 255, 255), 1)
            cv2.putText(out, 'REF Z177.5 DX%+d DY%+d px' % (cx-refx, cy-refy),
                        (8, h-12), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 215, 255), 1, cv2.LINE_AA)
    return out


def main():
    args = sys.argv[1:]
    overlay = 'overlay' in args
    device = next((arg.split('=', 1)[1] for arg in args if arg.startswith('--device=')), '/dev/video2')
    node = re.match(r'\A/dev/video([0-9]+)\Z', os.path.realpath(device))
    if node is None:
        sys.stderr.write('Wrist camera device is unavailable: %s\n' % device)
        sys.exit(1)
    cap = cv2.VideoCapture(int(node.group(1)))
    if not cap.isOpened():
        cap.release()
        sys.exit(1)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, -1)
            if overlay:
                frame = annotate(frame)
            ok, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok:
                continue
            payload = jpeg.tobytes()
            sys.stdout.write(struct.pack('!I', len(payload)))
            sys.stdout.write(payload)
            sys.stdout.flush()
            time.sleep(0.08)
    except (IOError, OSError):
        pass
    finally:
        cap.release()


if __name__ == '__main__':
    main()
