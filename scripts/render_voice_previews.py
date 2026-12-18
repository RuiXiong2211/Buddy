import asyncio
import os
from collections.abc import Mapping
from pathlib import Path

from voice_agent.config.modes import PersonaConfig, load_personas
from voice_agent.http.personas_api import (
    DEFAULT_PREVIEW_DIR,
    DEFAULT_PREVIEW_TEXT,
    PREVIEW_SAMPLE_RATE,
    PREVIEW_TEXTS,
    pcm16_to_wav,
    preview_filename,
)
from voice_agent.models.builders import make_live_gpu_worker


async def _synthesize_all(personas: Mapping[str, PersonaConfig]) -> dict[str, bytes]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from voice_agent.models.kokoro_tts import KokoroTTS

    worker = make_live_gpu_worker()
    try:
        tts = await KokoroTTS.create(worker)
        rendered: dict[str, bytes] = {}
        for persona in personas.values():
            text = PREVIEW_TEXTS.get(persona.id, DEFAULT_PREVIEW_TEXT)
            cancel = asyncio.Event()
            chunks = [
                chunk
                async for chunk in tts.synthesize(
                    text,
                    cancel_event=cancel,
                    voice=persona.voice,
                    speed=persona.speed,
                )
            ]
            rendered[preview_filename(persona)] = pcm16_to_wav(
                b"".join(chunks), sample_rate=PREVIEW_SAMPLE_RATE
            )
        return rendered
    finally:
        worker.close()


def render_previews(output_dir: Path = DEFAULT_PREVIEW_DIR) -> None:
    personas = load_personas()
    rendered = asyncio.run(_synthesize_all(personas))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, wav_bytes in rendered.items():
        (output_dir / name).write_bytes(wav_bytes)
        print(f"wrote {output_dir / name} ({len(wav_bytes)} bytes)")
    for stale in output_dir.glob("*.wav"):
        if stale.name not in rendered:
            stale.unlink()
            print(f"removed stale {stale}")


if __name__ == "__main__":
    render_previews()
