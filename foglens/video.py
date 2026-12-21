from collections import Counter
import math
from pathlib import Path
import subprocess
import time

import cv2
import imageio_ffmpeg

from foglens.model import fit
from foglens.pipeline import annotate, counts


def mp4_writer(path, width, height, fps, audio=None):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "pipe:0"]
    if audio is not None:
        command += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-af", "apad", "-shortest"]
    command += ["-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "21",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)


def process_video(pipeline, source, output, update):
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(source))
    writer = None
    totals = Counter()
    frame_number = 0
    last_preview = 0.0
    try:
        update(stage="Opening video")
        if not cap.isOpened():
            raise ValueError("Could not open this video. Try an MP4 or WebM file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 0 < fps <= 240:
            raise ValueError("Could not read the video frame rate.")
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(reported) if math.isfinite(reported) and reported > 0 else None
        if total and total / fps > 180:
            raise ValueError("The video is longer than three minutes.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_number >= math.ceil(180 * fps):
                raise ValueError("The video is longer than three minutes.")
            frame = fit(frame, 960)
            if writer is None:
                h, w = frame.shape[:2]
                writer = mp4_writer(output, w, h, fps, source)
            update(stage="Removing fog", frame=frame_number, total=total)
            clean = pipeline.defog(frame)
            update(stage="Detecting objects", frame=frame_number)
            detections = pipeline.detect(clean)
            output_frame = annotate(clean, detections)
            writer.stdin.write(output_frame.tobytes())
            frame_number += 1
            current = counts(detections)
            totals.update(current)
            now = time.monotonic()
            if now - last_preview >= 0.35:
                ok, preview = cv2.imencode(".jpg", fit(output_frame, 640))
                if ok:
                    update(preview=preview.tobytes(), preview_frame=frame_number, counts=current)
                last_preview = now
        if writer is None:
            raise ValueError("This video contains no decodable frames.")
        update(stage="Finishing MP4", frame=frame_number)
        writer.stdin.close()
        if writer.wait() != 0 or not Path(output).is_file():
            raise ValueError("The output video could not be encoded.")
    finally:
        cap.release()
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait()
        if writer is not None and not writer.stdin.closed:
            writer.stdin.close()
    elapsed = time.perf_counter() - start
    update(stage="Complete", frame=frame_number, total=frame_number, counts=dict(totals),
           fps=round(frame_number / elapsed, 2), done=True)
