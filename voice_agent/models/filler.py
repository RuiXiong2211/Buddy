import re

CANONICAL_FILLED_PAUSE = "uh"

_CANDIDATE = re.compile(r"(?<![\w'-])(ah+|uh+|er+)(?![\w'-])", re.IGNORECASE)
_PREV_WORD = re.compile(r"([A-Za-z']+)\s*$")
_ERR_VERB_CUES = frozenset(
    (
        "to",
        "not",
        "may",
        "might",
        "can",
        "could",
        "will",
        "would",
        "should",
        "must",
        "never",
        "often",
        "rarely",
        "don't",
        "doesn't",
        "didn't",
        "won't",
    )
)
_AH_ACK_FOLLOW = re.compile(
    r"^(?:,\s*|\s+)(?:"
    r"i\s+see|yes|yeah|right|okay|ok|got\s+it|good|great|thanks|thank\s+you|"
    r"of\s+course|that\s+makes\s+sense|sure|true|indeed|nice|no|wait"
    r")\b",
    re.IGNORECASE,
)


def _previous_word(text: str, start: int) -> str:
    match = _PREV_WORD.search(text[:start])
    return match.group(1).lower() if match else ""


def _should_keep(token: str, text: str, start: int, end: int) -> bool:
    if token == "ER":
        return True
    lower = token.lower()
    if lower == "err" and _previous_word(text, start) in _ERR_VERB_CUES:
        return True
    if lower.startswith("ah"):
        rest = text[end:]
        if rest.startswith("!"):
            return True
        if _previous_word(text, start) == "say":
            return True
        if _AH_ACK_FOLLOW.match(rest):
            return True
    return False


def normalize_filled_pauses(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        token = match.group(1)
        if _should_keep(token, text, match.start(1), match.end(1)):
            return token
        return CANONICAL_FILLED_PAUSE

    return _CANDIDATE.sub(replace, text)
