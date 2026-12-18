import os
from pathlib import Path


def resolve_local_model_path(model_id: str, *, use_mlx_audio_patterns: bool = False) -> Path:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    candidate = Path(model_id).expanduser()
    if candidate.exists():
        return candidate
    from huggingface_hub import snapshot_download

    allow_patterns: list[str] | None = None
    if use_mlx_audio_patterns:
        from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS

        allow_patterns = list(DEFAULT_ALLOW_PATTERNS)
    return Path(
        snapshot_download(
            model_id,
            local_files_only=True,
            allow_patterns=allow_patterns,
        )
    )
