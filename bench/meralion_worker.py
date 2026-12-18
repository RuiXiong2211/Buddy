import argparse
import json
import os
import re
import resource
import sys
import threading
import time
import wave
from importlib import metadata
from pathlib import Path

SAMPLE_RATE = 16000
REPO = "MERaLiON/MERaLiON-3-3B-ASR"
REVISION = "9f226d738dee62c60a2f43b0ab7b9a2585a132c3"
ASR_PROMPT = "Please transcribe this speech."
ASR_CONTENT = (
    f"Instruction: {ASR_PROMPT} \n"
    "Follow the text instruction based on the following audio: <SpeechHere>"
)
GENERATION = {"max_new_tokens": 512, "do_sample": False, "no_repeat_ngram_size": 6}
SPEAKER_TAG = re.compile(r"^\s*(?:<Speaker\d+>:?|Speaker \d+:)\s*")
PACKAGES = ("torch", "transformers", "tokenizers", "huggingface-hub", "safetensors", "numpy")
GB = 1e9


def strip_speaker_tag(text: str) -> str:
    return SPEAKER_TAG.sub("", text.strip(), count=1).strip()


def rss_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / GB


def read_wav(path: str):
    import numpy as np

    with wave.open(path, "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16 kHz mono 16-bit PCM")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


class MemorySampler:
    def __init__(self, torch, device: str, interval_s: float = 0.25):
        self.torch = torch
        self.device = device
        self.interval_s = interval_s
        self.driver_peak = 0
        self.current_peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self) -> None:
        if self.device != "mps":
            return
        self.driver_peak = max(self.driver_peak, self.torch.mps.driver_allocated_memory())
        self.current_peak = max(self.current_peak, self.torch.mps.current_allocated_memory())

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample()

    def __enter__(self) -> "MemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.sample()


def mps_stats(torch, device: str) -> dict:
    if device != "mps":
        return {}
    return {
        "mps_driver_allocated_gb": torch.mps.driver_allocated_memory() / GB,
        "mps_current_allocated_gb": torch.mps.current_allocated_memory() / GB,
    }


def load(device: str, dtype_name: str):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    dtype = getattr(torch, dtype_name)
    began = time.perf_counter()
    path = snapshot_download(REPO, revision=REVISION, ignore_patterns=["assets/*"])
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        path, trust_remote_code=True, torch_dtype=dtype, attn_implementation="eager"
    )
    model = model.to(device).eval()
    prompt = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": ASR_CONTENT}], tokenize=False, add_generation_prompt=True
    )
    return torch, processor, model, prompt, dtype, time.perf_counter() - began, path


def transcribe(torch, processor, model, prompt: str, dtype, device: str, audio) -> dict:
    began = time.perf_counter()
    inputs = processor(text=[prompt], audios=[audio], return_tensors="pt", padding=True).to(device)
    for key, value in inputs.items():
        if value.dtype.is_floating_point:
            inputs[key] = value.to(dtype)
    with torch.inference_mode():
        generated = model.generate(**inputs, **GENERATION)
    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    raw = processor.batch_decode(new_tokens[None], skip_special_tokens=True)[0]
    pad_id = model.generation_config.pad_token_id
    return {
        "raw_text": raw,
        "text": strip_speaker_tag(raw),
        "tokens": int((new_tokens != pad_id).sum().item()),
        "wall_s": time.perf_counter() - began,
    }


def run(manifest: dict, device: str, dtype_name: str) -> dict:
    torch, processor, model, prompt, dtype, load_s, path = load(device, dtype_name)
    audio = read_wav(manifest["wav"])
    load_info = {
        "load_s": load_s,
        "rss_peak_gb_after_load": rss_gb(),
        **mps_stats(torch, device),
    }
    chunks = manifest["chunks"]

    def clip(chunk: dict):
        return audio[int(chunk["start_s"] * SAMPLE_RATE) : int(chunk["end_s"] * SAMPLE_RATE)]

    cold = None
    if chunks:
        cold = transcribe(torch, processor, model, prompt, dtype, device, clip(chunks[0]))
        cold["audio_s"] = chunks[0]["end_s"] - chunks[0]["start_s"]
    results = []
    with MemorySampler(torch, device) as sampler:
        began = time.perf_counter()
        for chunk in chunks:
            row = transcribe(torch, processor, model, prompt, dtype, device, clip(chunk))
            row.update(idx=chunk["idx"], start_s=chunk["start_s"], end_s=chunk["end_s"])
            results.append(row)
            sampler.sample()
            print(f"chunk {chunk['idx']} {row['wall_s']:.2f}s {row['tokens']} tok", flush=True)
        wall_s = time.perf_counter() - began
    return {
        "device": device,
        "dtype": dtype_name,
        "snapshot": path,
        "revision": REVISION,
        "prompt_content": ASR_CONTENT,
        "prompt_rendered": prompt,
        "generation": GENERATION,
        "generation_config_json": model.generation_config.to_dict(),
        "attn_implementation": "eager",
        "venv_packages": {name: metadata.version(name) for name in PACKAGES},
        "load": load_info,
        "cold_first_chunk": cold,
        "transcribe_wall_s": wall_s,
        "audio_s": sum(c["end_s"] - c["start_s"] for c in chunks),
        "mps_driver_peak_gb": sampler.driver_peak / GB,
        "mps_current_peak_gb": sampler.current_peak / GB,
        "rss_peak_gb": rss_gb(),
        "chunks": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    manifest = json.loads(args.manifest.read_text())
    result = run(manifest, args.device, args.dtype)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
