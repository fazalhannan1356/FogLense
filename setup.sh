#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-python3}"
if ! "$python_bin" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
  printf 'FogLens uses Python 3.12. Set PYTHON_BIN=python3.12 if needed.\n' >&2
  exit 1
fi
"$python_bin" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p third_party models
if [[ ! -d third_party/PaddleDetection/.git ]]; then
  git clone --depth 1 --branch v2.8.1 https://github.com/PaddlePaddle/PaddleDetection.git third_party/PaddleDetection
fi
expected=59d5f5ebebc2a380f5f07dd413a056b75af01f2a
actual=$(git -C third_party/PaddleDetection rev-parse HEAD)
if [[ "$actual" != "$expected" ]]; then
  printf 'PaddleDetection v2.8.1 is required. Found commit %s.\n' "$actual" >&2
  exit 1
fi
model=models/picodet_s_320_coco_lcnet
if [[ ! -f "$model/model.pdiparams" || ! -f "$model/model.pdmodel" || ! -f "$model/infer_cfg.yml" ]]; then
  tmp=$(mktemp)
  trap 'rm -f "$tmp"' EXIT
  curl -fL --retry 2 https://paddledet.bj.bcebos.com/deploy/Inference/picodet_s_320_coco_lcnet.tar -o "$tmp"
  printf "%s  %s\n" 6fc3cd275b071ca09a322f59c45278972d8c4d2a918b61ebad74e78046553a27 "$tmp" | sha256sum -c -
  tar -xf "$tmp" -C models
fi
if [[ ! -f models/aodnet.pdparams ]]; then
  printf 'The trained checkpoint is missing. Follow the training steps in README.md.\n' >&2
  exit 1
fi
