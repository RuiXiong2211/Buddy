_TERMINATORS = frozenset(".!?;:")
_CASED_ABBREVIATIONS = frozenset(
    (
        "Mr",
        "Mrs",
        "Ms",
        "Dr",
        "Prof",
        "Sr",
        "Jr",
        "St",
        "No",
        "Fig",
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Sept",
        "Oct",
        "Nov",
        "Dec",
    )
)
_LOWER_ABBREVIATIONS = frozenset(
    (
        "vs",
        "etc",
        "inc",
        "ltd",
        "co",
        "corp",
        "dept",
        "approx",
        "est",
        "e.g",
        "i.e",
        "a.m",
        "p.m",
        "u.s",
        "u.k",
        "ph.d",
    )
)


def _token_bounds(text: str, dot_index: int) -> tuple[int, str]:
    start = dot_index
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return start, text[start:dot_index].lstrip("\"'([{")


def _previous_word(text: str, token_start: int) -> str:
    end = token_start
    while end > 0 and text[end - 1].isspace():
        end -= 1
    start = end
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return text[start:end].lstrip("\"'([{")


def _is_capitalised_word(word: str) -> bool:
    cleaned = word.rstrip(".")
    if not cleaned or not cleaned[0].isupper():
        return False
    if not any(ch.isalpha() for ch in cleaned):
        return False
    return len(cleaned) == 1 or not cleaned.isupper()


def _is_non_breaking_period(text: str, dot_index: int) -> bool:
    if dot_index > 0 and text[dot_index - 1] == ".":
        return True
    token_start, token = _token_bounds(text, dot_index)
    if not token:
        return True
    if token in _CASED_ABBREVIATIONS or token.lower() in _LOWER_ABBREVIATIONS:
        return True
    parts = token.split(".")
    if len(parts) > 1:
        return all(len(part) == 1 and part.isalpha() for part in parts)
    if len(token) == 1 and token.isupper():
        return _is_capitalised_word(_previous_word(text, token_start))
    return False


class ClauseSplitter:
    def __init__(self, *, opening_comma_words: int = 8) -> None:
        self._opening_comma_words = opening_comma_words
        self._buffer = ""
        self._emitted_first = False

    def push(self, chunk: str) -> list[str]:
        if not chunk:
            return []
        self._buffer += chunk
        clauses: list[str] = []
        while True:
            split_at = self._find_split_index()
            if split_at is None:
                break
            clause = self._buffer[:split_at].strip()
            self._buffer = self._buffer[split_at:].lstrip()
            if clause:
                clauses.append(clause)
                self._emitted_first = True
        return clauses

    def flush(self) -> list[str]:
        tail = self._buffer.strip()
        self._buffer = ""
        if not tail:
            return []
        self._emitted_first = True
        return [tail]

    def reset(self) -> None:
        self._buffer = ""
        self._emitted_first = False

    def _find_split_index(self) -> int | None:
        text = self._buffer
        limit = len(text) - 1
        for i in range(limit):
            ch = text[i]
            if not text[i + 1].isspace():
                continue
            if ch in _TERMINATORS:
                if ch == "." and _is_non_breaking_period(text, i):
                    continue
                return i + 1
            if ch == "," and not self._emitted_first:
                prefix = text[:i].strip()
                if len(prefix.split()) >= self._opening_comma_words:
                    return i + 1
        return None
