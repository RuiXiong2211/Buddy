import os
from dataclasses import dataclass

from voice_agent.gpu_worker import GpuWorker, read_stall_grace_s, read_stall_limit_s
from voice_agent.models.protocols import LLM, TTS, VAD, DiagramAnalyzer, FinalSTT, StreamingSTT

ALLOW_TEST_STALL_ENV = "VOICE_AGENT_ALLOW_TEST_STALL"
STALL_LLM_ENV = "VOICE_AGENT_STALL_LLM_S"
MODELS_ENV = "VOICE_AGENT_MODELS"
FAKE_MODELS_ENV = "VOICE_AGENT_FAKE_MODELS"


@dataclass(slots=True)
class ModelBundle:
    worker: GpuWorker
    vad: VAD
    streaming_stt: StreamingSTT
    final_stt: FinalSTT
    llm: LLM
    tts: TTS

    def close(self) -> None:
        self.worker.close()


def read_test_stall_s() -> float:
    if os.environ.get(ALLOW_TEST_STALL_ENV) != "1":
        return 0.0
    raw = os.environ.get(STALL_LLM_ENV, "").strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0


def make_live_gpu_worker() -> GpuWorker:
    return GpuWorker(
        stall_limit_s=read_stall_limit_s(),
        stall_grace_s=read_stall_grace_s(),
        exit_on_oom=True,
    )


def is_fake_models_env() -> bool:
    return os.environ.get(FAKE_MODELS_ENV) == "1" or os.environ.get(MODELS_ENV) == "fake"


async def build_real_models(
    *,
    warm_up_tokens: int = 16000,
    stall_llm_s: float | None = None,
) -> ModelBundle:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from voice_agent.models.kokoro_tts import KokoroTTS
    from voice_agent.models.nemotron_stt import NemotronStreamingSTT
    from voice_agent.models.qwen_asr import QwenFinalSTT
    from voice_agent.models.qwen_llm import QwenLLM
    from voice_agent.models.silero_vad import SileroVAD

    stall = read_test_stall_s() if stall_llm_s is None else max(0.0, stall_llm_s)
    worker = make_live_gpu_worker()
    try:
        vad = SileroVAD()
        streaming_stt = await NemotronStreamingSTT.create(worker)
        final_stt = await QwenFinalSTT.create(worker)
        await final_stt.warm_up()
        llm = await QwenLLM.create(worker, stall_s=stall)
        tts = await KokoroTTS.create(worker)
        if warm_up_tokens > 0:
            await llm.warm_up(depth_tokens=warm_up_tokens)
        return ModelBundle(
            worker=worker,
            vad=vad,
            streaming_stt=streaming_stt,
            final_stt=final_stt,
            llm=llm,
            tts=tts,
        )
    except BaseException:
        worker.close()
        raise


async def build_fake_models(
    *,
    warm_up_tokens: int = 16000,
    stall_llm_s: float | None = None,
) -> ModelBundle:
    from voice_agent.models.devfakes import (
        DevFakeFinalSTT,
        DevFakeLLM,
        DevFakeStreamingSTT,
        DevFakeTTS,
        EnergyVAD,
    )

    stall = read_test_stall_s() if stall_llm_s is None else max(0.0, stall_llm_s)
    worker = GpuWorker()
    try:
        vad = EnergyVAD()
        streaming_stt = DevFakeStreamingSTT(worker)
        final_stt = DevFakeFinalSTT(worker)
        llm = DevFakeLLM(worker, first_token_delay_s=stall)
        tts = DevFakeTTS(worker)
        if warm_up_tokens > 0:
            await llm.warm_up(depth_tokens=warm_up_tokens)
        return ModelBundle(
            worker=worker,
            vad=vad,
            streaming_stt=streaming_stt,
            final_stt=final_stt,
            llm=llm,
            tts=tts,
        )
    except BaseException:
        worker.close()
        raise


async def build_real_diagram_analyzer() -> DiagramAnalyzer:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from voice_agent.models.qwen_vlm import QwenVlmAnalyzer

    return await QwenVlmAnalyzer.create()


async def build_fake_diagram_analyzer() -> DiagramAnalyzer:
    from voice_agent.models.fake_vlm import DevFakeDiagramAnalyzer

    return DevFakeDiagramAnalyzer()
