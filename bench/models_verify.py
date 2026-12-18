import os

os.environ["HF_HUB_OFFLINE"] = "1"

import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import scan_cache_dir, snapshot_download

from bench.models_fetch import REPOS, free_gb
from voice_agent.ops.stamp import write_result


def local_path(repo_id: str) -> str:
    return snapshot_download(repo_id, local_files_only=True)


def load_parakeet(repo_id: str) -> str:
    from parakeet_mlx import from_pretrained

    model = from_pretrained(repo_id)
    return type(model).__name__


def load_kokoro_mlx(repo_id: str) -> str:
    from mlx_audio.tts.utils import load_model

    model: Any = load_model(Path(local_path(repo_id)))
    results = model.generate("Hello there.", voice="af_heart", lang_code="a")
    return f"synth {sum(r.audio.shape[0] for r in results)} samples"


def load_kokoro_onnx(repo_id: str) -> str:
    from kokoro_onnx import Kokoro

    path = local_path(repo_id)
    kokoro = Kokoro(f"{path}/kokoro-v1.0.onnx", f"{path}/voices-v1.0.bin")
    samples, rate = kokoro.create("Hello there.", voice="af_heart", lang="en-us")
    return f"synth {len(samples)} samples @ {rate} Hz"


def load_silero(_: str) -> str:
    from silero_vad import load_silero_vad

    load_silero_vad(onnx=True)
    return "silero_vad.onnx (bundled in pip package)"


def load_llm(repo_id: str) -> str:
    from mlx_lm import generate, load

    loaded = load(repo_id)
    model, tokenizer = loaded[0], loaded[1]
    text = generate(model, tokenizer, prompt="Hello", max_tokens=4)
    return f"{type(model).__name__}; generated {len(tokenizer.encode(text))} tokens"


LOADERS = {
    "parakeet": load_parakeet,
    "kokoro-mlx": load_kokoro_mlx,
    "kokoro-onnx": load_kokoro_onnx,
    "silero": load_silero,
    "qwen36": load_llm,
    "gpt-oss": load_llm,
    "qwen4": load_llm,
}


def repo_record(repo_id: str) -> dict[str, Any]:
    for repo in scan_cache_dir().repos:
        if repo.repo_id != repo_id:
            continue
        revision = next(iter(repo.revisions))
        return {
            "repo_id": repo_id,
            "revision": revision.commit_hash,
            "size_gb": round(repo.size_on_disk / 1e9, 3),
        }
    return {"repo_id": repo_id, "revision": None, "size_gb": None}


def verify(key: str) -> dict[str, Any]:
    repo_id = REPOS.get(key, "")
    record: dict[str, Any] = repo_record(repo_id) if repo_id else {"repo_id": "pip:silero-vad"}
    start = time.perf_counter()
    try:
        record["loaded"] = LOADERS[key](repo_id)
        record["ok"] = True
    except Exception as exc:
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"[:500]
    record["load_s"] = round(time.perf_counter() - start, 2)
    return record


def main(keys: list[str]) -> None:
    results = {key: verify(key) for key in keys}
    for key, record in results.items():
        print(key, record)
    print(write_result("models", {"models": results, "disk_free_gb": round(free_gb(), 1)}))


if __name__ == "__main__":
    main(sys.argv[1:] or list(LOADERS))
