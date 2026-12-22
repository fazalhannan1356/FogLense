# Deployment readiness

FogLens is a CPU monitoring prototype, not a validated safety or driving system. The existing application uses FastAPI, PaddlePaddle 2.6.2 and local model weights. This repository includes a container deployment candidate; it is **not yet verified by a Docker build or production load test**.

## Local container smoke test (Linux amd64)

```bash
docker build --platform linux/amd64 -t foglens:local .
docker run --rm --name foglens -p 127.0.0.1:8000:8000 foglens:local
```

The first build downloads the pinned PaddleDetection source, Python dependencies and detector weights using the existing setup script. Startup loads the models. Open http://127.0.0.1:8000 and process the bundled simulated-fog sample. A second terminal can run:

```bash
curl --fail http://127.0.0.1:8000/api/v1/health
curl --fail -H 'Content-Type: image/jpeg' \
  --data-binary @samples/foggy-street.jpg \
  'http://127.0.0.1:8000/api/v1/frames?view=none'
```

Verify the ready response, JSON detection metadata, sample image and video rendering, malformed-JPEG rejection, frame size limit, and response while the single inference slot is occupied. Record CPU, memory and latency; do not extrapolate from the repository baseline.

## Remote deployment checklist

- Use an x86-64 CPU VM or container service with sufficient RAM, storage and CPU for the Paddle runtime. Measure actual memory usage before choosing a service.
- Set a strong `FOGLENS_API_TOKEN` through the hosting service's secret manager, never commit it.
- Bind port 8000 to loopback or a private network. Terminate HTTPS at a proxy; limit request bodies and rate-limit.
- The camera token only protects the camera API. **Do not expose the web upload/job routes to the public internet without separate authentication, quotas and resource limits.** Serve the static recorded portfolio demo publicly instead.
- Pass an Authorization Bearer header to authenticated camera endpoints. Keep any camera URL/credentials private.
- Run one Uvicorn worker first; the application has in-process state and a single processing queue. Measure concurrency before scaling.
- Confirm that container health checks become ready and that real requests function before sharing a URL.

## Portfolio proof

Use the existing screenshot, measured PSNR/SSIM and CPU FPS from `results/evaluation.json`. Clearly label the sample as simulated fog and the evaluation as five held-out pairs. Detection accuracy is unknown without ground-truth boxes. No physical USB or RTSP camera validation is claimed.

See [camera API details](CAMERA-API.md).

## Zero-cost browser inference

[Public browser demo](https://fazal-hannan-ai-portfolio.encouragingchord32.chatgpt.site/foglens-demo.html) runs the project's exact trained AOD-Net weights on-device via a Web Worker. It is a dehazing-only demo; the full Python pipeline remains separate. The 320px input limit keeps CPU usage bounded and the uploaded image never leaves the device. The included Node test validates the convolution architecture against a fixed reference tensor and verifies a real sample change. Start the static demo locally with `python -m http.server 8080 --directory docs/browser-demo`, then open http://localhost:8080.
