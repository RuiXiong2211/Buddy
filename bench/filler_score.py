import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

RECALL_GATE = 0.8
AGREEMENT_MIN = 0.9
GATED_KINDS = frozenset({"um", "uh"})
FILLED_PAUSE_VARIANTS = frozenset({"um", "uh", "umm", "uhm", "uhh", "er", "erm"})
SCRIPT_PATH = Path(__file__).resolve().parent / "filler_script.md"

_FENCE = re.compile(r"```script\n(.*?)```", re.S)
_SPAN = re.compile(r"\{[^}]*\}|[^\s{}]+")


@dataclass(frozen=True)
class Word:
    w: str
    s_ms: int
    e_ms: int


@dataclass(frozen=True)
class RefWord:
    w: str
    kind: str | None
    group: int | None


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9' ]", "", text.lower().replace("-", " ")).strip()


def canon(word: str) -> str:
    return "<fp>" if word in FILLED_PAUSE_VARIANTS else word


def group_tokens(tokens: Sequence[tuple[str, int, int]]) -> list[Word]:
    pieces: list[list] = []
    for text, s_ms, e_ms in tokens:
        text = text.replace("▁", " ")
        if pieces and not text.startswith(" "):
            pieces[-1][0] += text
            pieces[-1][2] = e_ms
            continue
        pieces.append([text, s_ms, e_ms])
    words = [Word(normalize(text), s, e) for text, s, e in pieces]
    return [w for w in words if w.w]


def parse_reference(text: str) -> list[RefWord]:
    fence = _FENCE.search(text)
    body = fence.group(1) if fence else text
    words: list[RefWord] = []
    group = 0
    for span in _SPAN.findall(body):
        if not span.startswith("{"):
            words.extend(RefWord(w, None, None) for w in normalize(span).split())
            continue
        phrase = normalize(span.strip("{}"))
        words.extend(RefWord(w, phrase, group) for w in phrase.split())
        group += 1
    return words


def align(ref: Sequence[RefWord], hyp: Sequence[Word]) -> dict[int, int]:
    matcher = SequenceMatcher(
        None, [canon(r.w) for r in ref], [canon(h.w) for h in hyp], autojunk=False
    )
    mapping: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            mapping[block.a + k] = block.b + k
    return mapping


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _recall_by_kind(ref: Sequence[RefWord], mapping: dict[int, int]) -> dict[str, dict]:
    groups: dict[int, tuple[str, list[int]]] = {}
    for i, r in enumerate(ref):
        if r.group is not None and r.kind is not None:
            groups.setdefault(r.group, (r.kind, []))[1].append(i)
    counts: dict[str, list[int]] = {}
    for kind, indexes in groups.values():
        entry = counts.setdefault(kind, [0, 0])
        entry[0] += 1
        entry[1] += all(i in mapping for i in indexes)
    return {
        kind: {"reference": n, "recalled": hit, "recall": _ratio(hit, n)}
        for kind, (n, hit) in counts.items()
    }


def score(ref: Sequence[RefWord], hyp: Sequence[Word]) -> dict:
    mapping = align(ref, hyp)
    ref_fp = [i for i, r in enumerate(ref) if r.kind in GATED_KINDS]
    hyp_fp = [j for j, h in enumerate(hyp) if h.w in FILLED_PAUSE_VARIANTS]
    matched_hyp = set(mapping.values())
    recalled = sum(i in mapping for i in ref_fp)
    correct = sum(j in matched_hyp for j in hyp_fp)
    recall = _ratio(recalled, len(ref_fp))
    return {
        "um_uh": {
            "reference": len(ref_fp),
            "recalled": recalled,
            "hypothesis": len(hyp_fp),
            "correct": correct,
            "recall": recall,
            "precision": _ratio(correct, len(hyp_fp)),
        },
        "by_kind": _recall_by_kind(ref, mapping),
        "gate_pass": recall is not None and recall >= RECALL_GATE,
        "words_matched": len(mapping),
        "reference_words": len(ref),
        "hypothesis_words": len(hyp),
    }


def timing_violations(words: Sequence[Word]) -> list[str]:
    if not words:
        return ["no word timings"]
    problems = []
    for i, word in enumerate(words):
        if word.e_ms < word.s_ms:
            problems.append(f"word {i} {word.w!r}: end before start")
        if i == 0:
            continue
        prev = words[i - 1]
        if word.s_ms < prev.s_ms:
            problems.append(f"word {i} {word.w!r}: start before previous start")
        if word.e_ms < prev.e_ms:
            problems.append(f"word {i} {word.w!r}: end before previous end")
    return problems


def whisper_words(data: dict) -> list[Word]:
    tokens = [
        (tok["text"], tok["offsets"]["from"], tok["offsets"]["to"])
        for segment in data.get("transcription", [])
        for tok in segment.get("tokens", [])
        if not tok["text"].startswith("[_")
    ]
    return group_tokens(tokens)


def non_contradiction(parakeet: Sequence[Word], whisper: Sequence[Word]) -> dict:
    a = [w.w for w in parakeet if w.w not in FILLED_PAUSE_VARIANTS]
    b = [w.w for w in whisper if w.w not in FILLED_PAUSE_VARIANTS]
    agreement = SequenceMatcher(None, a, b, autojunk=False).ratio()
    return {
        "non_filler_agreement": agreement,
        "parakeet_filled_pauses": len(parakeet) - len(a),
        "whisper_filled_pauses": len(whisper) - len(b),
        "pass": agreement >= AGREEMENT_MIN,
    }


def evaluate(ref: Sequence[RefWord], hyp: Sequence[Word], whisper: Sequence[Word] | None) -> dict:
    violations = timing_violations(hyp)
    result = {
        "score": score(ref, hyp),
        "timing_monotonic": not violations,
        "timing_violations": violations,
    }
    if whisper is None:
        return result
    result["whisper_score"] = score(ref, whisper)
    result["whisper_non_contradiction"] = non_contradiction(hyp, whisper)
    return result


def load_words(path: Path) -> list[Word]:
    return [Word(**item) for item in json.loads(path.read_text())]


def words_to_json(words: Sequence[Word]) -> list[dict]:
    return [asdict(w) for w in words]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score filler recall against the reference script")
    parser.add_argument("--hyp", type=Path, required=True, help="JSON list of {w, s_ms, e_ms}")
    parser.add_argument("--whisper", type=Path, help="whisper.cpp -ojf JSON output")
    parser.add_argument("--ref", type=Path, default=SCRIPT_PATH)
    args = parser.parse_args(argv)
    whisper = whisper_words(json.loads(args.whisper.read_text())) if args.whisper else None
    result = evaluate(parse_reference(args.ref.read_text()), load_words(args.hyp), whisper)
    print(json.dumps(result, indent=2))
    return 0 if result["score"]["gate_pass"] and result["timing_monotonic"] else 1


if __name__ == "__main__":
    sys.exit(main())
