import argparse
import sys
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEXT_PATH = FIXTURES / "echo-monologue.txt"
OUT_PATH = FIXTURES / "echo-monologue.wav"
MODEL_ID = "mlx-community/Kokoro-82M-bf16"
VOICE = "af_heart"
SAMPLE_RATE = 24000
GAP_MS = 500
TARGET_MINUTES = (9.0, 11.5)


def split_paragraphs(text: str) -> list[str]:
    return [" ".join(block.split()) for block in text.split("\n\n") if block.strip()]


def assemble(paragraphs: Sequence[np.ndarray], gap_ms: int, sample_rate: int) -> np.ndarray:
    gap = np.zeros(sample_rate * gap_ms // 1000, dtype=np.float32)
    pieces: list[np.ndarray] = []
    for audio in paragraphs:
        pieces.extend([audio.astype(np.float32), gap])
    return np.concatenate(pieces[:-1]) if pieces else gap[:0]


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def duration_warning(seconds: float) -> str | None:
    low, high = TARGET_MINUTES
    minutes = seconds / 60
    if low <= minutes <= high:
        return None
    return f"Monologue is {minutes:.1f} min, outside the {low}-{high} min target; edit the text."


def preflight(model_id: str, text_path: Path) -> str | None:
    if not text_path.is_file():
        return f"Missing text file: {text_path}"
    from huggingface_hub import try_to_load_from_cache

    for name in ("config.json", "kokoro-v1_0.safetensors", f"voices/{VOICE}.safetensors"):
        if not isinstance(try_to_load_from_cache(model_id, name), str):
            return f"Model not downloaded: {model_id} ({name} not in the Hugging Face cache)."
    return None


def synthesize(model, paragraph: str) -> np.ndarray:
    parts = [
        np.array(result.audio, dtype=np.float32).reshape(-1)
        for result in model.generate(text=paragraph, voice=VOICE, speed=1.0, lang_code="a")
    ]
    return np.concatenate(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the Kokoro echo monologue WAV")
    parser.add_argument("--text", type=Path, default=TEXT_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args(argv)
    problem = preflight(args.model, args.text)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    from mlx_audio.tts.utils import load_model

    model = load_model(args.model)
    paragraphs = split_paragraphs(args.text.read_text())
    audio = assemble([synthesize(model, p) for p in paragraphs], GAP_MS, SAMPLE_RATE)
    write_wav(args.out, audio, SAMPLE_RATE)
    seconds = len(audio) / SAMPLE_RATE
    print(f"wrote {args.out} ({seconds / 60:.2f} min, {SAMPLE_RATE} Hz)")
    warning = duration_warning(seconds)
    if warning:
        print(warning, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
