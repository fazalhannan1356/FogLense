# FogLens camera API

FogLens accepts individual JPEG frames from a camera adapter, recorder, dashboard, or another application. It removes haze with AOD-Net and returns PicoDet-S detections. Use the output for experimental video monitoring. The system has not been validated for driving decisions or vehicle control.

## Try it with the road sample

From the project folder, start FogLens with `./run.sh`. In a second terminal:

```bash
.venv/bin/python -m foglens.camera --file samples/foggy-street.mp4 --latest-jpeg /tmp/foglens-latest.jpg
```

The adapter emits one JSON object per successful frame on standard output. Its summary goes to standard error. With `--latest-jpeg` it overwrites a single local annotated JPEG after each success. Each frame of a local file is sent in order. There is no need for an active camera to run this demo.

## Connect a camera

```bash
.venv/bin/python -m foglens.camera --device 0
.venv/bin/python -m foglens.camera --rtsp 'rtsp://CAMERA_ADDRESS/STREAM_PATH'
```

USB cameras work through an OS camera device index. The RTSP source needs an OpenCV build with the FFmpeg backend and the stream URL from the camera or recorder. If the connection drops, the adapter reopens the source. Live sources keep one waiting frame and replace it with each newer frame. This avoids an application queue that grows when the camera is faster than inference. Camera and encoder buffering can still add delay. [OpenCV video capture properties](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html)

The adapter runs where the camera is reachable and can send frames to a separate inference machine with `--api https://your-foglens-host`. For a dashcam or recorder, use its USB capture device or supported RTSP feed. For a mobile app or your own camera SDK, send the JPEG body directly. The API does not open camera URLs on behalf of clients.

## HTTP interface

```bash
curl --fail-with-body http://127.0.0.1:8000/api/v1/health
curl --fail-with-body -H 'Content-Type: image/jpeg' \
  --data-binary @samples/foggy-street.jpg \
  'http://127.0.0.1:8000/api/v1/frames?view=none'
```

- `GET /api/v1/health` reports readiness and frame limits. The OpenAPI schema is at `/api/openapi.json`.
- `POST /api/v1/frames` takes a raw JPEG up to 4 MiB and 12 megapixels. Frames with a long edge above 960 pixels are resized for processing. JPEG orientation is applied on decode.
- The JSON result gives `width`, `height`, `processing_ms`, `detections` and per-class `counts` for that frame. Each detection gives a `label`, confidence `score`, and `box` as `[x1,y1,x2,y2]` in processed-frame pixels, measured from its top-left corner. Counts are per frame. This API does not track objects across frames.
- `view=none` returns detection metadata only. `view=refined` adds a base64 JPEG of the defogged frame. `view=annotated` adds a base64 JPEG with boxes and class labels. Both options use the `jpeg_base64` field.
- `400` means an invalid JPEG, `401` means the camera API token is missing or incorrect, `413` means the frame exceeds the size limit, and `415` means the request did not declare `image/jpeg`. When camera inference is already busy, the API returns `503` rather than queueing another frame. For live feeds, wait for a newer frame and respect the `Retry-After` header.

## Deploy for a remote camera

Set `FOGLENS_API_TOKEN` in the server environment before starting FogLens. Configure the client with the same environment variable, or send the value in `Authorization: Bearer …`. The token applies to the camera endpoints. Keep FogLens listening on loopback and put an authenticated HTTPS reverse proxy or private gateway in front of it. Route only `/api/v1/` to the backend for camera clients. Limit request bodies to 4 MiB at the proxy and allow only authorized camera clients. Standard online inference uses local model files and does not need a cloud service.

The adapter processed the bundled 60-frame, 640 × 360 road clip at 9.62 FPS on the project CPU with annotated JPEG output over localhost. This test used a file source. USB cameras and physical RTSP streams were not tested on this machine. The live adapter skips stale frames when it cannot keep up. Measure latency and throughput with your own resolution, network and hardware. Visibility, camera vibration, rain, darkness and dense fog can change the model's output.
