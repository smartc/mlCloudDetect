#!/usr/bin/env bash
# Point model.onnx at a dated model and restart the service.
#   ./switch_model.sh 20261212     # new model (Dec 2026 retrain)
#   ./switch_model.sh 20260315     # roll back to the March model
# Each model.<date>.onnx loads its own weights file; model.onnx.data stays pointed at the March weights,
# whose ONNX file refers to that name.
set -euo pipefail
cd "$(dirname "$0")"
m="model.${1:?usage: $0 <date>}.onnx"
[[ -f "$m" ]] || { echo "no $m"; ls model.*.onnx; exit 1; }
ln -sfn "$m" model.onnx
echo "model.onnx -> $(readlink model.onnx)"
sudo systemctl restart mlCloudDetect
sleep 3
systemctl is-active mlCloudDetect
