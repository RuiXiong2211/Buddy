#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV

MODELS=(
  mlx-community/Qwen3.6-35B-A3B-4bit
  mlx-community/Qwen3-ASR-1.7B-8bit
  mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit
  mlx-community/Kokoro-82M-bf16
)
MIN_MEMORY_GB=32
MIN_FREE_DISK_GB=30

fail() { echo "setup: $*" >&2; exit 1; }
warn() { echo "setup: warning: $*" >&2; }

[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || fail "Buddy needs an Apple Silicon Mac (MLX)."

memory_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
(( memory_gb >= MIN_MEMORY_GB )) ||
  warn "${memory_gb} GB memory. Loading the models needs 24 GB free, so ${MIN_MEMORY_GB} GB is the practical minimum."

free_gb=$(df -g "$HOME" | awk 'NR == 2 { print $4 }')
(( free_gb >= MIN_FREE_DISK_GB )) ||
  warn "${free_gb} GB free disk. The models need about 24 GB."

for tool in uv ffmpeg node; do
  command -v "$tool" >/dev/null || fail "$tool is missing. Install it with: brew install $tool"
done

echo "setup: installing Python dependencies"
uv sync

echo "setup: building the web app"
(cd web/app && npm ci && npm run build)

for model in "${MODELS[@]}"; do
  echo "setup: fetching $model (skipped if already downloaded)"
  HF_HUB_OFFLINE=0 uv run hf download "$model" >/dev/null
done

echo "setup: done. Start Buddy with: uv run python -m voice_agent"
