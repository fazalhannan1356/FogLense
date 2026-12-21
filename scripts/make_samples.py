import argparse
from pathlib import Path

import cv2
import numpy as np

from foglens.video import mp4_writer

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
args = parser.parse_args()
cap = cv2.VideoCapture(str(args.source))
cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
writer = mp4_writer("samples/foggy-street.mp4", 640, 360, 12)
original_fps = cap.get(cv2.CAP_PROP_FPS)
step = max(1, round(original_fps / 12))
ramp = np.linspace(0, 1, 360, dtype=np.float32)[:, None, None]
fog = 0.32 + 0.15 * np.sin(ramp * np.pi)
airlight = np.array([242, 238, 230], dtype=np.float32)
try:
    for index in range(60):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Source ended before the demo clip could be extracted")
        frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        hazy = np.rint(frame * (1 - fog) + airlight * fog).astype(np.uint8)
        if index == 20:
            cv2.imwrite("samples/foggy-street.jpg", hazy, [cv2.IMWRITE_JPEG_QUALITY, 95])
        writer.stdin.write(hazy.tobytes())
        for _ in range(step - 1):
            cap.grab()
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError("Failed to encode the demo clip")
finally:
    cap.release()
    if writer.poll() is None:
        writer.kill()
        writer.wait()
    if not writer.stdin.closed:
        writer.stdin.close()
