from collections import Counter
from hashlib import sha256
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import paddle
import yaml
from paddle.inference import Config, create_predictor

from foglens.model import AODNet, restore

ROOT = Path(__file__).resolve().parent.parent
DETECTOR = ROOT / "models/picodet_s_320_coco_lcnet"
CHECKPOINT = ROOT / "models/aodnet.pdparams"
THRESHOLD = 0.35
CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "train"}


class PicoDet:
    """PaddleDetection's published COCO inference graph with built-in NMS."""

    def __init__(self, directory=DETECTOR):
        cfg = yaml.safe_load((directory / "infer_cfg.yml").read_text())
        resize, norm, permute = cfg["Preprocess"]
        if [resize["type"], norm["type"], permute["type"]] != ["Resize", "NormalizeImage", "Permute"]:
            raise ValueError("Unexpected PicoDet export preprocessing")
        self.h, self.w = resize["target_size"]
        self.interp = resize["interp"]
        self.mean = np.array(norm["mean"], dtype=np.float32)
        self.std = np.array(norm["std"], dtype=np.float32)
        self.labels = cfg["label_list"]
        config = Config(str(directory / "model.pdmodel"), str(directory / "model.pdiparams"))
        config.disable_gpu()
        config.set_cpu_math_library_num_threads(4)
        config.disable_glog_info()
        self.predictor = create_predictor(config)
        self.inputs = {k: self.predictor.get_input_handle(k) for k in self.predictor.get_input_names()}
        self.outputs = [self.predictor.get_output_handle(k) for k in self.predictor.get_output_names()]

    def predict(self, image):
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(image, (self.w, self.h), interpolation=self.interp),
                           cv2.COLOR_BGR2RGB)
        rgb = (rgb.astype(np.float32) / 255 - self.mean) / self.std
        tensors = {
            "image": np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]),
            "scale_factor": np.array([[self.h / h, self.w / w]], dtype=np.float32),
            "im_shape": np.array([[self.h, self.w]], dtype=np.float32),
        }
        for name, handle in self.inputs.items():
            value = tensors["image" if name == "x" else name]
            handle.reshape(value.shape)
            handle.copy_from_cpu(value)
        self.predictor.run()
        values = [handle.copy_to_cpu() for handle in self.outputs]
        boxes = next(array for array in values if array.ndim == 2 and array.shape[1] == 6)
        result = []
        for category, score, *coordinates in boxes:
            if category < 0 or score < THRESHOLD:
                continue
            label = self.labels[int(category)]
            if label in CLASSES:
                x1, y1, x2, y2 = map(float, coordinates)
                box = [max(0, min(w - 1, x1)), max(0, min(h - 1, y1)),
                       max(0, min(w - 1, x2)), max(0, min(h - 1, y2))]
                if box[2] > box[0] and box[3] > box[1]:
                    result.append({"label": label, "score": float(score), "box": box})
        return result


def counts(detections):
    return dict(Counter(item["label"] for item in detections).most_common())


def annotate(image, detections):
    output = image.copy()
    scale = max(0.45, min(output.shape[:2]) / 900)
    for item in detections:
        x1, y1, x2, y2 = map(round, item["box"])
        color = (227, 233, 107) if item["label"] == "person" else (114, 224, 255)
        label = f"{item['label']} {item['score']:.0%}"
        (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        text_y = max(h + 5, y1 - 5)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, max(1, round(scale * 3)))
        cv2.rectangle(output, (x1, text_y - h - 4), (x1 + w + 6, text_y + baseline + 2), color, -1)
        cv2.putText(output, label, (x1 + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (20, 24, 24), 1, cv2.LINE_AA)
    return output


def inference_files(checkpoint):
    prefix = checkpoint.with_name(checkpoint.stem + "_cpu")
    return (prefix.with_suffix(".pdmodel"), prefix.with_suffix(".pdiparams"),
            prefix.with_suffix(".checkpoint.sha256"))


def load_aodnet(checkpoint):
    graph, weights, digest = inference_files(checkpoint)
    if all(path.is_file() for path in (graph, weights, digest)):
        if digest.read_text().strip() == sha256(checkpoint.read_bytes()).hexdigest():
            config = Config(str(graph), str(weights))
            config.disable_gpu()
            config.set_cpu_math_library_num_threads(2)
            config.disable_glog_info()
            config.enable_mkldnn()
            config.set_mkldnn_cache_capacity(4)
            predictor = create_predictor(config)
            input_handle = predictor.get_input_handle(predictor.get_input_names()[0])
            output_handle = predictor.get_output_handle(predictor.get_output_names()[0])

            def estimate(batch):
                input_handle.reshape(batch.shape)
                input_handle.copy_from_cpu(batch)
                predictor.run()
                return output_handle.copy_to_cpu()

            return estimate, "Paddle Inference / oneDNN"
    net = AODNet()
    net.set_state_dict(paddle.load(str(checkpoint)))
    net.eval()

    @paddle.no_grad()
    def estimate(batch):
        return net.estimate(paddle.to_tensor(batch)).numpy()

    return estimate, "Paddle eager CPU"


class Pipeline:
    def __init__(self, checkpoint=CHECKPOINT):
        if not checkpoint.is_file() or not (DETECTOR / "model.pdiparams").is_file():
            raise FileNotFoundError("Local model files are missing. See the README setup steps.")
        paddle.set_device("cpu")
        cv2.setNumThreads(1)
        self.estimate, self.defog_backend = load_aodnet(checkpoint)
        self.detector = PicoDet()
        self.lock = Lock()

    def defog(self, image):
        with self.lock:
            return restore(self.estimate, image)

    def detect(self, image):
        with self.lock:
            return self.detector.predict(image)
