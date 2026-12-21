"""Versioned, stateless camera-frame integration for FogLens."""

import base64
from hmac import compare_digest
from io import BytesIO
from threading import BoundedSemaphore
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from foglens.model import fit
from foglens.pipeline import THRESHOLD, annotate, counts

router = APIRouter(prefix="/api/v1", tags=["Camera"])
MAX_BYTES = 4 * 1024**2
MAX_PIXELS = 12_000_000
MAX_EDGE = 960


class Detection(BaseModel):
    label: str
    score: float
    box: tuple[float, float, float, float]


class FrameResult(BaseModel):
    width: int
    height: int
    processing_ms: float
    detections: list[Detection]
    counts: dict[str, int]
    jpeg_base64: str | None = None


def process_frame(pipeline, data, view):
    start = perf_counter()
    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as header:
            if header.width * header.height > MAX_PIXELS:
                raise HTTPException(413, "JPEG exceeds the 12 megapixel limit.")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (UnidentifiedImageError, OSError, cv2.error) as exc:
        raise HTTPException(400, "Could not decode the JPEG frame.") from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "JPEG exceeds the 12 megapixel limit.") from exc
    if image is None:
        raise HTTPException(400, "Could not decode the JPEG frame.")

    clean = pipeline.defog(fit(image, MAX_EDGE))
    detections = pipeline.detect(clean)
    height, width = clean.shape[:2]
    encoded = None
    if view != "none":
        output = annotate(clean, detections) if view == "annotated" else clean
        ok, jpeg = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise HTTPException(500, "Could not encode the resulting JPEG.")
        encoded = base64.b64encode(jpeg).decode("ascii")
    return FrameResult(width=width, height=height, detections=detections, counts=counts(detections),
                       jpeg_base64=encoded, processing_ms=round((perf_counter() - start) * 1000, 2))


def configure_camera_api(state, token):
    state.camera_token = token.encode()
    state.camera_slot = BoundedSemaphore(1)


def authenticate(request):
    expected = request.app.state.camera_token
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if expected and (scheme.lower() != "bearer" or not compare_digest(supplied.encode(), expected)):
        raise HTTPException(401, "A valid camera API token is required.",
                            headers={"WWW-Authenticate": "Bearer"})


@router.get("/health")
def health(request: Request):
    authenticate(request)
    return {"status": "ready", "api_version": "1", "max_frame_bytes": MAX_BYTES,
            "max_frame_pixels": MAX_PIXELS, "max_output_edge": MAX_EDGE,
            "confidence_threshold": THRESHOLD}


@router.post("/frames", response_model=FrameResult, response_model_exclude_none=True,
             openapi_extra={"requestBody": {"required": True, "content": {
                 "image/jpeg": {"schema": {"type": "string", "format": "binary"}}
             }}},
             responses={400: {"description": "Invalid JPEG"}, 401: {"description": "Invalid token"},
                        413: {"description": "Frame too large"}, 415: {"description": "Expected JPEG"},
                        503: {"description": "Busy. Send a newer frame on the next attempt."}})
async def submit_frame(request: Request, view: Literal["none", "refined", "annotated"] = "none"):
    """Defog a camera frame, detect objects, and optionally return a processed JPEG."""
    authenticate(request)
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "image/jpeg":
        raise HTTPException(415, "Send a raw JPEG body with Content-Type: image/jpeg.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "JPEG exceeds the 4 MiB limit.")
        data.extend(chunk)
    slot = request.app.state.camera_slot
    if not slot.acquire(blocking=False):
        raise HTTPException(503, "Camera inference is busy. Send a newer frame on the next attempt.",
                            headers={"Retry-After": "1"})
    try:
        return await run_in_threadpool(process_frame, request.app.state.pipeline, bytes(data), view)
    finally:
        slot.release()
