from pathlib import Path
from typing import Any

import numpy as np

VAD_SAMPLE_RATE = 16000
VAD_WINDOW_SAMPLES = 512
VAD_WINDOW_BYTES = VAD_WINDOW_SAMPLES * 2


def _create_silero_session() -> Any:
    import onnxruntime as ort
    import silero_vad

    model_path = Path(silero_vad.__file__).parent / "data" / "silero_vad.onnx"
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class SileroVAD:
    def __init__(self, *, session: Any | None = None) -> None:
        self._session = _create_silero_session() if session is None else session
        self._sr = np.array(VAD_SAMPLE_RATE, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def speech_probability(self, pcm_16k: bytes) -> float:
        if len(pcm_16k) != VAD_WINDOW_BYTES:
            raise ValueError(
                f"VAD requires {VAD_WINDOW_SAMPLES}-sample ({VAD_WINDOW_BYTES}-byte) windows, "
                f"got {len(pcm_16k)} bytes"
            )
        samples = np.frombuffer(pcm_16k, dtype="<i2").astype(np.float32) / 32768.0
        window = samples.reshape(1, VAD_WINDOW_SAMPLES)
        inputs = np.concatenate([self._context, window], axis=1)
        outputs = self._session.run(
            None,
            {"input": inputs, "state": self._state, "sr": self._sr},
        )
        self._state = np.asarray(outputs[1], dtype=np.float32)
        self._context = inputs[:, -64:]
        return float(np.asarray(outputs[0]).reshape(-1)[0])
