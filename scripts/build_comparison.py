from pathlib import Path

import cv2

from foglens.model import restore
from foglens.pipeline import CHECKPOINT, ROOT, load_aodnet
from foglens.video import mp4_writer

DESTINATION = ROOT / "samples/comparison"


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def refine_video(estimate, original, destination):
    capture = cv2.VideoCapture(str(original))
    writer = None
    frame_count = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError(f"Could not read {original}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            clean = restore(estimate, frame)
            if writer is None:
                height, width = frame.shape[:2]
                writer = mp4_writer(destination, width, height, fps)
                save_image(DESTINATION / "video-original.jpg", frame)
                save_image(DESTINATION / "video-refined.jpg", clean)
            writer.stdin.write(clean.tobytes())
            frame_count += 1
        if writer is None:
            raise ValueError(f"No frames could be read from {original}")
        writer.stdin.close()
        if writer.wait() != 0:
            raise OSError(f"Could not encode {destination}")
    finally:
        capture.release()
        if writer is not None:
            if writer.poll() is None:
                writer.kill()
                writer.wait()
            if not writer.stdin.closed:
                writer.stdin.close()
    return frame_count, fps


def main():
    cv2.setNumThreads(1)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    estimate, backend = load_aodnet(CHECKPOINT)
    frames, fps = refine_video(estimate, ROOT / "samples/foggy-street.mp4",
                               DESTINATION / "video-refined.mp4")
    print(f"Processed {frames} video frames at {fps:g} playback FPS using {backend}.")


if __name__ == "__main__":
    main()
