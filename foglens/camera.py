"""Send frames from a USB camera, RTSP camera, or local clip to the FogLens API."""

import argparse
import base64
from contextlib import contextmanager
from http.client import HTTPException as HTTPClientError
import json
import os
from pathlib import Path
import sys
from threading import Condition, Event, Thread
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import cv2


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LatestFrame:
    """A one-frame buffer. The reader overwrites any frame inference has not picked up."""

    def __init__(self, source):
        self.source = source
        self.ready = Condition()
        self.stopped = Event()
        self.frame = None
        self.number = 0
        self.thread = Thread(target=self.read, daemon=True, name="camera-capture")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join(timeout=6)

    def read(self):
        while not self.stopped.is_set():
            if isinstance(self.source, str):
                capture = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000
                ])
            else:
                capture = cv2.VideoCapture(self.source)
            try:
                while not self.stopped.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        break
                    with self.ready:
                        self.number += 1
                        self.frame = frame
                        self.ready.notify()
            finally:
                capture.release()
            if self.stopped.is_set():
                return
            with self.ready:
                self.frame = None
            print("Camera unavailable. Reconnecting...", file=sys.stderr, flush=True)
            self.stopped.wait(2)

    def frames(self):
        seen = 0
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.frame is not None and self.number > seen, timeout=6)
                if not self.thread.is_alive():
                    raise RuntimeError("The camera capture thread stopped.")
                if self.frame is None or self.number == seen:
                    continue
                seen, frame = self.number, self.frame
            yield seen, frame


@contextmanager
def open_frames(args):
    if args.file is not None:
        capture = cv2.VideoCapture(str(args.file))
        try:
            if not capture.isOpened():
                raise RuntimeError("Could not open the local video file.")

            def file_frames():
                number = 0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        return
                    number += 1
                    yield number, frame

            yield file_frames()
        finally:
            capture.release()
        return

    with LatestFrame(args.rtsp if args.rtsp is not None else args.device) as camera:
        yield camera.frames()


def send_frame(opener, url, frame, token):
    height, width = frame.shape[:2]
    if max(height, width) > 960:
        scale = 960 / max(height, width)
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Could not encode the camera frame.")
    headers = {"Content-Type": "image/jpeg"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, data=jpeg.tobytes(), headers=headers, method="POST")
    with opener.open(request, timeout=5) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--device", type=int, help="USB or built-in camera index, e.g. 0")
    source.add_argument("--rtsp", help="RTSP or RTSPS URL for an IP camera")
    source.add_argument("--file", type=Path, help="Process every frame of a local clip in order")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="FogLens server base URL")
    parser.add_argument("--latest-jpeg", type=Path, help="Replace this file with the latest annotated frame")
    parser.add_argument("--max-results", type=int, help="Stop after this many successful frames")
    args = parser.parse_args()
    if args.device is not None and args.device < 0:
        parser.error("--device must be nonnegative")
    if args.max_results is not None and args.max_results < 1:
        parser.error("--max-results must be positive")
    if args.rtsp and urlsplit(args.rtsp).scheme not in {"rtsp", "rtsps"}:
        parser.error("--rtsp requires an rtsp:// or rtsps:// URL")
    api = urlsplit(args.api)
    if api.scheme not in {"http", "https"} or not api.hostname or api.query or api.fragment:
        parser.error("--api must be an HTTP or HTTPS base URL")
    token = os.environ.get("FOGLENS_API_TOKEN", "")
    if token and api.scheme != "https" and api.hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Use HTTPS when sending the API token to a remote host")
    if args.latest_jpeg:
        args.latest_jpeg.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(NoRedirect())
    view = "annotated" if args.latest_jpeg else "none"
    url = f"{args.api.rstrip('/')}/api/v1/frames?view={view}"
    cv2.setNumThreads(1)
    start = perf_counter()
    processed = dropped = unsuccessful = previous = 0
    try:
        with open_frames(args) as frames:
            for number, frame in frames:
                dropped += max(0, number - previous - 1)
                previous = number
                t0 = perf_counter()
                try:
                    result = send_frame(opener, url, frame, token)
                except HTTPError as exc:
                    with exc:
                        if exc.code != 503 or args.file is not None:
                            detail = exc.read(500).decode(errors="replace")
                            raise RuntimeError(f"Camera API returned HTTP {exc.code}: {detail}") from exc
                        delay = exc.headers.get("Retry-After", "1")
                    unsuccessful += 1
                    sleep(min(int(delay), 10) if delay.isascii() and delay.isdecimal() and len(delay) < 4 else 1)
                    continue
                except (URLError, TimeoutError, HTTPClientError) as exc:
                    if args.file is not None:
                        raise RuntimeError(f"Cannot reach the camera API: {exc}") from exc
                    unsuccessful += 1
                    print("Camera API unavailable. Retrying with a newer frame.", file=sys.stderr)
                    sleep(1)
                    continue

                round_trip_ms = round((perf_counter() - t0) * 1000, 2)
                if args.latest_jpeg:
                    pending = args.latest_jpeg.with_name(f".{args.latest_jpeg.name}.{os.getpid()}.tmp")
                    pending.write_bytes(base64.b64decode(result.pop("jpeg_base64"), validate=True))
                    pending.replace(args.latest_jpeg)
                print(json.dumps({"camera_frame": number, "round_trip_ms": round_trip_ms, **result}),
                      flush=True)
                processed += 1
                if processed == args.max_results:
                    break
    except KeyboardInterrupt:
        pass
    elapsed = perf_counter() - start
    print(json.dumps({"processed": processed, "skipped_before_send": dropped,
                      "unsuccessful_requests": unsuccessful, "elapsed_seconds": round(elapsed, 3),
                      "processed_fps": round(processed / elapsed, 2)}), file=sys.stderr, flush=True)
    return 0 if processed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
