# -*- coding: utf-8 -*-
# Runs on the observing robot. It only opens its front camera.
import cv2
import fcntl
import os
import struct
import sys
import time

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap.release()
    sys.exit(1)
# Use the camera's automatic exposure because room lighting can change.
try:
    control_fd = os.open('/dev/video0', os.O_RDWR)
    try:
        for control, value in ((0x009a0901, 3),):
            fcntl.ioctl(control_fd, 0xc008561c, struct.pack('Ii', control, value))
    finally:
        os.close(control_fd)
except (IOError, OSError) as exc:
    sys.stderr.write('Exposure adjustment unavailable: %s\n' % exc)
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ok, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            continue
        payload = jpeg.tobytes()
        sys.stdout.write(struct.pack('!I', len(payload)))
        sys.stdout.write(payload)
        sys.stdout.flush()
        time.sleep(.1)
except (IOError, OSError):
    pass
finally:
    cap.release()
