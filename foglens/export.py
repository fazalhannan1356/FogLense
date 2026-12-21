import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import paddle

from foglens.model import AODNet
from foglens.pipeline import CHECKPOINT, inference_files


class CorrectionGraph(paddle.nn.Layer):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.estimate(image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    paddle.set_device("cpu")
    checkpoint = args.checkpoint
    checksum = sha256(checkpoint.read_bytes()).hexdigest()
    model = AODNet()
    model.set_state_dict(paddle.load(str(checkpoint)))
    graph = CorrectionGraph(model)
    graph.eval()
    spec = paddle.static.InputSpec([1, 3, None, None], "float32", "image")
    graph_file, weights, digest = inference_files(checkpoint)
    with TemporaryDirectory(dir=checkpoint.parent) as directory:
        prefix = Path(directory) / "aodnet"
        paddle.jit.save(graph, str(prefix), input_spec=[spec])
        if checksum != sha256(checkpoint.read_bytes()).hexdigest():
            raise RuntimeError("The checkpoint changed during export")
        digest.unlink(missing_ok=True)
        prefix.with_suffix(".pdmodel").replace(graph_file)
        prefix.with_suffix(".pdiparams").replace(weights)
        pending = prefix.with_suffix(".sha256")
        pending.write_text(checksum + "\n")
        pending.replace(digest)
    print(f"Exported CPU inference graph for {checkpoint.name}")


if __name__ == "__main__":
    main()
