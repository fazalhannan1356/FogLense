# FogLens

**Applied computer vision · CPU inference · FastAPI**

FogLens removes haze from images and video, then detects people and vehicles. It runs locally on a CPU and offers both a browser interface and an HTTP API for camera integrations.

![FogLens showing the original, defogged and detected views of a street scene](results/image-app.png)

## Quick project overview

| Capability | Implementation |
|---|---|
| Haze removal | AOD-Net, trained on paired O-HAZE scenes |
| Object detection | Official COCO-pretrained PicoDet-S |
| Application | Browser UI and camera-frame HTTP API |
| Inference | Local CPU runtime |
| Deployment status | Local prototype; container deployment candidate (not yet build-tested) |

**Important:** FogLens is a research and monitoring prototype, not validated for driving decisions or vehicle control. Detection accuracy is unmeasured.

## Try the demo

**[Run live AOD-Net dehazing in your browser](https://fazal-hannan-ai-portfolio.encouragingchord32.chatgpt.site/foglens-demo.html).** Uses the project's trained AOD-Net checkpoint on-device. Processes images without sending them to a server. This lightweight public demo does not run PicoDet, video inference or the camera API. See [browser inference source](docs/browser-demo/index.html) and [deployment notes](docs/DEPLOYMENT.md).

Open [the comparison page](samples/comparison/index.html) from a local copy of the repository to play the original and refined street clip side by side. The sample has simulated fog. The comparison works offline without a server. [See the video comparison screenshot](results/comparison-video.png).

## Run the app

The tested setup uses Ubuntu 24.04 x86-64 and Python 3.12. Install Python 3.12 with its venv module, Git and curl.

```bash
./setup.sh
./run.sh
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Leave the server terminal open while uploading an image or video. The page includes bundled samples and previews video processing before offering the finished MP4.

Setup downloads the dependencies, PaddleDetection v2.8.1 source and the official PicoDet-S inference export. The trained AOD-Net checkpoint and its CPU inference export are bundled. After setup, the app uses local model files and runs offline.

## Container and remote deployment

See the [deployment guide](docs/DEPLOYMENT.md) for a Docker smoke test, proxy and access-control requirements. The container configuration requires verification on a Linux amd64 Docker host.

## Connect a camera

Keep the app running and try the API with the bundled road clip:

```bash
.venv/bin/python -m foglens.camera --file samples/foggy-street.mp4 --latest-jpeg /tmp/foglens-latest.jpg
```

The adapter also accepts a USB camera with `--device 0` or an IP camera with `--rtsp rtsp://CAMERA/STREAM`. Live capture keeps the newest waiting frame when inference falls behind. Send individual JPEG frames to `POST /api/v1/frames` to get labels, scores, boxes and counts. The response can also include a refined or annotated JPEG. [Camera setup, API examples and remote deployment](docs/CAMERA-API.md).

## How it works

```mermaid
flowchart LR
    A[Image, video frame or camera JPEG] --> B[Decode and resize]
    B --> C[AOD-Net removes haze]
    C --> D[PicoDet-S detects people and vehicles]
    D --> E[Browser preview or API response]
```

The project implements the published AOD-Net architecture and trains it from scratch on paired O-HAZE images. PicoDet-S uses the official COCO-pretrained PaddleDetection weights. The web app, camera adapter, API, and evaluation pipeline are project contributions.

## Measured results

| Measure | Result |
| --- | ---: |
| PSNR on five held-out O-HAZE pairs | 13.60 → 19.59 dB |
| SSIM on the same pairs | 0.6202 → 0.7568 |
| Defogging and detection on CPU | 8.53 FPS |
| Browser video job including MP4 encoding | 9.82 FPS |
| Camera API with annotated JPEG output over localhost | 9.62 FPS |

The API speed used a recorded 60-frame clip. Physical USB and RTSP cameras still need testing. The evaluated media had no ground-truth detection boxes, so detection accuracy remains unmeasured. FogLens is a monitoring prototype. [Evaluation data](results/evaluation.json) · [Browser checks](results/browser-test.json)

## Reproduce training

Download [O-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/) from its authors. Put the archive at `data/O-HAZE.zip`, then run:

```bash
.venv/bin/python -m scripts.prepare_ohaze
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m foglens.train
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m foglens.export
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m foglens.evaluate
```

Preparation selects 26 training, five validation and five test scenes. The checkpoint with the lowest validation error is exported for inference. The public repository ships the split manifest and measured results.

## Credits

- [Model and dataset sources](licenses/DATA-SOURCES.md), [PaddleDetection license](licenses/PaddleDetection-LICENSE), and [street demo license](licenses/CC-BY-3.0.txt)
