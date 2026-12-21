import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
import paddle
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from foglens.pipeline import ROOT, THRESHOLD, Pipeline, annotate, counts
from foglens.train import load_manifest, read_pair


def quality(image, reference):
    return {
        "psnr_db": float(peak_signal_noise_ratio(reference, image, data_range=255)),
        "ssim": float(structural_similarity(reference, image, data_range=255, channel_axis=2)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/pairs.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    pairs, root = load_manifest(args.manifest, "test")
    if not pairs or args.repeats < 1:
        parser.error("At least one test pair and one timing repeat are required")
    pipeline = Pipeline()
    images = [read_pair(root, entry, 640) for entry in pairs]
    pipeline.detect(pipeline.defog(images[0][0]))
    before_totals, after_totals = Counter(), Counter()
    scene_metrics = []
    for pair, (hazy, clear) in zip(pairs, images):
        restored = pipeline.defog(hazy)
        before, after = pipeline.detect(hazy), pipeline.detect(restored)
        before_totals.update(counts(before))
        after_totals.update(counts(after))
        scene_metrics.append({"scene": pair["scene"], "resolution": list(hazy.shape[:2][::-1]),
                              "hazy": quality(hazy, clear), "restored": quality(restored, clear),
                              "detections_before": before, "detections_after": after})
    defog_seconds = det_seconds = pipeline_seconds = 0.0
    for _ in range(args.repeats):
        for hazy, _ in images:
            start = time.perf_counter()
            pipeline.detect(hazy)
            det_seconds += time.perf_counter() - start
            start = time.perf_counter()
            clean = pipeline.defog(hazy)
            middle = time.perf_counter()
            pipeline.detect(clean)
            end = time.perf_counter()
            defog_seconds += middle - start
            pipeline_seconds += end - start
    n = len(pairs) * args.repeats
    demo = cv2.imread(str(ROOT / "samples/foggy-street.jpg"))
    if demo is None:
        raise ValueError("The demo image is missing")
    demo_clean = pipeline.defog(demo)
    demo_before, demo_after = pipeline.detect(demo), pipeline.detect(demo_clean)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output.parent / "demo-before.jpg"), annotate(demo, demo_before))
    cv2.imwrite(str(args.output.parent / "demo-after.jpg"), annotate(demo_clean, demo_after))
    clip = cv2.VideoCapture(str(ROOT / "samples/foggy-street.mp4"))
    video_before, video_after = Counter(), Counter()
    frames = 0
    try:
        while True:
            ok, frame = clip.read()
            if not ok:
                break
            video_before.update(counts(pipeline.detect(frame)))
            video_after.update(counts(pipeline.detect(pipeline.defog(frame))))
            frames += 1
    finally:
        clip.release()
    if not frames:
        raise ValueError("The demo video is missing or unreadable")
    result = {
        "paddle": paddle.__version__, "device": "cpu", "threshold": THRESHOLD, "defog_backend": pipeline.defog_backend,
        "test_pairs": len(pairs), "timing_passes": n,
        "quality_means": {kind: {metric: float(np.mean([item[kind][metric] for item in scene_metrics]))
                                 for metric in ("psnr_db", "ssim")} for kind in ("hazy", "restored")},
        "fps": {"detector_only": n / det_seconds, "defog_only": n / defog_seconds,
                "defog_and_detect": n / pipeline_seconds},
        "detection_counts": {"before": dict(before_totals), "after": dict(after_totals)},
        "demo": {"before": counts(demo_before), "after": counts(demo_after),
                 "detections_before": demo_before, "detections_after": demo_after},
        "demo_video": {"frames": frames, "before": dict(video_before), "after": dict(video_after)},
        "detection_accuracy": "Unavailable without bounding-box ground truth.",
        "per_scene": scene_metrics,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_scene"}, indent=2))


if __name__ == "__main__":
    main()
