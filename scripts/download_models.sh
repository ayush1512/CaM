#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)/models}"
mkdir -p "$MODELS_DIR"

fetch() {
    local name="$1"
    local url="$2"
    local dest="$MODELS_DIR/$name"
    if [[ -s "$dest" ]]; then
        echo "[skip] $name already exists ($dest)"
        return 0
    fi
    echo "[download] $name from $url"
    curl -fL --retry 3 --retry-delay 2 -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
    sha256sum "$dest"
}

fetch "det_2.5g.onnx" "https://huggingface.co/WePrompt/buffalo_m/resolve/main/det_2.5g.onnx"
fetch "edgeface_s_gamma_05.onnx" "https://huggingface.co/yakhyo/uniface-weights/resolve/main/edgeface_s_gamma_05.onnx"
fetch "enet_b0_8_best_vgaf.onnx" "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx"

if [[ "${FETCH_BENCH_ALTS:-0}" == "1" ]]; then
    fetch "det_500m.onnx" "https://huggingface.co/WePrompt/buffalo_s/resolve/main/det_500m.onnx" || true
    fetch "edgeface_xs_gamma_06.onnx" "https://huggingface.co/yakhyo/uniface-weights/resolve/main/edgeface_xs_gamma_06.onnx" || true
fi

ls -lh "$MODELS_DIR"
