class EchoGuard:
    def __init__(
        self,
        *,
        threshold: float = 0.5,
        speaking_ms: int = 200,
        idle_ms: int = 100,
        headphones_ms: int | None = None,
        headphones: bool = False,
    ) -> None:
        self.threshold = threshold
        self.speaking_ms = speaking_ms
        self.idle_ms = idle_ms
        self.headphones_ms = idle_ms if headphones_ms is None else headphones_ms
        self.headphones = headphones
        self._sustained_ms = 0

    @property
    def sustained_ms(self) -> int:
        return self._sustained_ms

    def required_ms(self, *, agent_speaking: bool) -> int:
        if self.headphones:
            return self.headphones_ms
        if not agent_speaking:
            return self.idle_ms
        return self.speaking_ms

    def update(self, speech_prob: float, frame_ms: int, *, agent_speaking: bool) -> bool:
        if speech_prob < self.threshold:
            self._sustained_ms = 0
            return False
        self._sustained_ms += frame_ms
        return self._sustained_ms >= self.required_ms(agent_speaking=agent_speaking)

    def reset(self) -> None:
        self._sustained_ms = 0
