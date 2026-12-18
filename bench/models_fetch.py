import shutil
import sys

from huggingface_hub import HfApi, snapshot_download

MIN_FREE_GB = 100
REPOS = {
    "parakeet": "mlx-community/parakeet-tdt-0.6b-v2",
    "kokoro-mlx": "mlx-community/Kokoro-82M-bf16",
    "kokoro-onnx": "fastrtc/kokoro-onnx",
    "qwen36": "mlx-community/Qwen3.6-35B-A3B-4bit",
    "gpt-oss": "mlx-community/gpt-oss-20b-MXFP4-Q4",
    "qwen4": "mlx-community/Qwen4-35B-A3B-4bit-text",
}


def free_gb() -> float:
    return shutil.disk_usage("/").free / 1e9


def repo_size_gb(repo_id: str) -> float:
    info = HfApi().model_info(repo_id, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings or []) / 1e9


def main(key: str) -> int:
    repo_id = REPOS[key]
    size = repo_size_gb(repo_id)
    print(f"{repo_id}: {size:.2f} GB; free before: {free_gb():.1f} GB", flush=True)
    if free_gb() - size < MIN_FREE_GB:
        print("refusing: would leave less than 100 GB free", file=sys.stderr)
        return 1
    path = snapshot_download(repo_id)
    print(f"downloaded to {path}; free after: {free_gb():.1f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
