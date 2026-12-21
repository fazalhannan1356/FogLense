from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import shutil
import tempfile
from threading import Lock
import time
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np

from foglens.camera_api import configure_camera_api, router as camera_router
from foglens.model import fit
from foglens.pipeline import ROOT, Pipeline, annotate, counts
from foglens.video import process_video

STATIC = Path(__file__).parent / "static"
MIME = {"original.jpg": "image/jpeg", "defogged.jpg": "image/jpeg", "detected.jpg": "image/jpeg",
        "preview.jpg": "image/jpeg", "detected.mp4": "video/mp4"}


@asynccontextmanager
async def lifespan(app):
    app.state.pipeline = Pipeline()
    configure_camera_api(app.state, os.environ.get("FOGLENS_API_TOKEN", ""))
    app.state.jobs = {}
    app.state.lock = Lock()
    with tempfile.TemporaryDirectory(prefix="foglens-") as directory, ThreadPoolExecutor(1) as worker:
        app.state.directory = Path(directory)
        app.state.worker = worker
        yield


app = FastAPI(title="FogLens Camera API", version="1.0.0", lifespan=lifespan,
              openapi_url="/api/openapi.json", docs_url=None, redoc_url=None)
app.include_router(camera_router)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/samples", StaticFiles(directory=ROOT / "samples"), name="samples")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


def start_job(kind):
    with app.state.lock:
        now = time.monotonic()
        jobs = app.state.jobs
        for key, job in list(jobs.items()):
            if job["state"].get("done") and now - job["touched"] > 3600:
                shutil.rmtree(job["path"], ignore_errors=True)
                del jobs[key]
        if sum(not job["state"].get("done") for job in jobs.values()) >= 3:
            raise HTTPException(429, "The local queue is full. Retry when a job finishes.")
        key = uuid4().hex
        path = app.state.directory / key
        path.mkdir()
        jobs[key] = {"path": path, "touched": now, "state": {"kind": kind, "stage": "Queued"}}
        return key, path


def update(key, **state):
    with app.state.lock:
        job = app.state.jobs[key]
        job["touched"] = time.monotonic()
        job["state"].update(state)


def run_job(key, path, kind):
    source = path / "input"
    pipeline = app.state.pipeline
    try:
        if kind == "video":
            process_video(pipeline, source, path / "detected.mp4", lambda **s: update(key, **s))
            return
        update(key, stage="Reading image")
        original = cv2.imdecode(np.frombuffer(source.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if original is None or original.size == 0:
            raise ValueError("Could not read this image. Try a JPG, PNG or WebP file.")
        original = fit(original, 1600)
        update(key, stage="Removing fog")
        clean = pipeline.defog(original)
        update(key, stage="Detecting objects")
        before, after = pipeline.detect(original), pipeline.detect(clean)
        for filename, image in (("original.jpg", original), ("defogged.jpg", clean),
                                ("detected.jpg", annotate(clean, after))):
            if not cv2.imwrite(str(path / filename), image):
                raise OSError(f"Could not save {filename}")
        update(key, stage="Complete", done=True, before=counts(before), after=counts(after))
    except ValueError as exc:
        update(key, stage="Failed", done=True, error=str(exc))
    except Exception:
        logging.exception("FogLens processing failed")
        update(key, stage="Failed", done=True, error="Processing failed. See the terminal for details.")
    finally:
        source.unlink(missing_ok=True)


@app.post("/api/jobs/{kind}", status_code=202, include_in_schema=False)
def submit(kind: str, file: UploadFile = File(...)):
    if kind not in {"image", "video"}:
        raise HTTPException(404)
    key, path = start_job(kind)
    limit = (20 if kind == "image" else 150) * 1024**2
    size = 0
    try:
        with (path / "input").open("wb") as output:
            while chunk := file.file.read(1024**2):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File exceeds the {limit // 1024**2} MB limit.")
                output.write(chunk)
        if not size:
            raise HTTPException(400, "The uploaded file is empty.")
        app.state.worker.submit(run_job, key, path, kind)
    except Exception:
        with app.state.lock:
            app.state.jobs.pop(key, None)
        shutil.rmtree(path, ignore_errors=True)
        raise
    return {"id": key}


def read_job(key):
    with app.state.lock:
        job = app.state.jobs.get(key)
        if job is None:
            raise HTTPException(404, "This result has expired.")
        job["touched"] = time.monotonic()
        return job["path"], job["state"].copy()


@app.get("/api/jobs/{key}", include_in_schema=False)
def status(key: str):
    _, state = read_job(key)
    state.pop("preview", None)
    return state


@app.get("/api/jobs/{key}/files/{name}", include_in_schema=False)
def file(key: str, name: str, download: bool = False):
    if name not in MIME:
        raise HTTPException(404)
    directory, state = read_job(key)
    if name == "preview.jpg" and state.get("preview"):
        return Response(state["preview"], media_type=MIME[name], headers={"Cache-Control": "no-store"})
    path = directory / name
    if not state.get("done") or state.get("error") or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type=MIME[name], filename=name if download else None)
