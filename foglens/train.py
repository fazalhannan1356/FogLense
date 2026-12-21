import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import paddle

from foglens.model import AODNet, fit, tensor


def read_pair(root, entry, longest):
    hazy = cv2.imread(str(root / entry["hazy"]))
    clean = cv2.imread(str(root / entry["clean"]))
    if hazy is None or clean is None or hazy.shape != clean.shape:
        raise ValueError(f"Pair {entry['scene']} is unreadable or misaligned")
    return fit(hazy, longest), fit(clean, longest)


def load_manifest(file, split):
    root = file.parent
    return [item for item in json.loads(file.read_text()) if item["split"] == split], root


def patches(pairs, rng, steps, batch, size):
    for _ in range(steps):
        inputs, targets = [], []
        for index in rng.integers(len(pairs), size=batch):
            hazy, clean = pairs[index]
            h, w = hazy.shape[:2]
            y, x = rng.integers(h - size + 1), rng.integers(w - size + 1)
            a, b = hazy[y:y+size, x:x+size], clean[y:y+size, x:x+size]
            if rng.integers(2):
                a, b = a[:, ::-1], b[:, ::-1]
            inputs.append(tensor(a))
            targets.append(tensor(b))
        yield paddle.to_tensor(np.stack(inputs)), paddle.to_tensor(np.stack(targets))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/pairs.json"))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--output", type=Path, default=Path("models/aodnet.pdparams"))
    args = parser.parse_args()
    if args.epochs < 1 or args.steps < 1:
        parser.error("Epochs and steps must be positive")
    paddle.set_device("cpu")
    cv2.setNumThreads(1)
    paddle.seed(42)
    rng = np.random.default_rng(42)
    training, root = load_manifest(args.manifest, "train")
    validation, _ = load_manifest(args.manifest, "val")
    if not training or not validation:
        raise ValueError("The manifest needs training and validation scenes")
    train = [read_pair(root, entry, 640) for entry in training]
    val = [(paddle.to_tensor(tensor(a)[None]), paddle.to_tensor(tensor(b)[None]))
           for a, b in (read_pair(root, entry, 640) for entry in validation)]
    net = AODNet()
    schedule = paddle.optimizer.lr.CosineAnnealingDecay(0.001, args.epochs, eta_min=0.0001)
    optimizer = paddle.optimizer.Adam(learning_rate=schedule, parameters=net.parameters(),
                                      grad_clip=paddle.nn.ClipGradByGlobalNorm(0.1))
    mse = paddle.nn.MSELoss()
    best = float("inf")
    history = []
    start = time.perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        net.train()
        losses = []
        for x, y in patches(train, rng, args.steps, batch=6, size=64):
            loss = mse(net(x), y)
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            losses.append(float(loss.item()))
        schedule.step()
        net.eval()
        with paddle.no_grad():
            val_loss = float(np.mean([mse(net(x).clip(0, 1), y).item() for x, y in val]))
        entry = {"epoch": epoch, "train_mse": float(np.mean(losses)), "val_mse": val_loss}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            pending = args.output.with_suffix(".tmp.pdparams")
            paddle.save(net.state_dict(), str(pending))
            pending.replace(args.output)
    metadata = {"seed": 42, "train_scenes": len(training), "validation_scenes": len(validation),
                "patch_size": 64, "batch_size": 6, "steps_per_epoch": args.steps,
                "parameters": sum(int(p.numel()) for p in net.parameters()),
                "best_epoch": best_epoch, "training_seconds": time.perf_counter() - start,
                "epochs": history}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
