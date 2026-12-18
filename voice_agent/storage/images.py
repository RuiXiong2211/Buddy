import contextlib
import io
import json
import logging
import re
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from voice_agent.config.analysis import (
    DIAGRAM_IMAGE_HARD_CEILING,
    DIAGRAM_IMAGE_MAX_LONG_SIDE,
    MAX_IMAGE_DIMENSION_PX,
    MAX_IMAGE_QUESTION_CHARS,
    MAX_IMAGE_REVIEWS_PER_SESSION,
    MAX_IMAGE_UPLOAD_BYTES,
)
from voice_agent.fsutil import (
    _fsync_dir,
    atomic_write_bytes,
    atomic_write_json,
    ensure_private_dir,
)
from voice_agent.storage.sessions import (
    PNG_SIGNATURE,
    PayloadTooLargeError,
    SessionNotFoundError,
    SessionStore,
    utc_iso,
)

logger = logging.getLogger(__name__)

IMAGES_DIRNAME = "images"
IMAGE_ID_RE = re.compile(r"^[a-f0-9]{16}$")
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_VALID_STATUSES = frozenset(("pending", "running", "done", "failed"))


class ImageValidationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class MaxImageReviewsError(Exception):
    pass


def is_valid_image_id(image_id: str) -> bool:
    return bool(IMAGE_ID_RE.fullmatch(image_id))


def detect_image_format(raw: bytes) -> str | None:
    if raw.startswith(PNG_SIGNATURE):
        return "PNG"
    if raw.startswith(_JPEG_SIGNATURE):
        return "JPEG"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "WEBP"
    return None


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def _fit_long_side(size: tuple[int, int], cap: int) -> tuple[int, int]:
    width, height = size
    long_side = max(width, height)
    if long_side <= cap:
        return width, height
    scale = cap / long_side
    return max(1, round(width * scale)), max(1, round(height * scale))


def validate_and_downscale_image(
    raw: bytes,
    *,
    max_long_side: int = DIAGRAM_IMAGE_MAX_LONG_SIDE,
    hard_ceiling: int = DIAGRAM_IMAGE_HARD_CEILING,
) -> tuple[bytes, str]:
    if not raw:
        raise ImageValidationError("empty_image", "Image file is empty.")
    if len(raw) > MAX_IMAGE_UPLOAD_BYTES:
        raise PayloadTooLargeError("Image exceeds 10 MB limit.")
    expected_fmt = detect_image_format(raw)
    if expected_fmt is None:
        raise ImageValidationError("unsupported_format", "Image must be PNG, JPEG, or WebP.")
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        try:
            img = Image.open(io.BytesIO(raw))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError("invalid_image", "Could not decode image.") from exc
        if img.format != expected_fmt:
            raise ImageValidationError(
                "format_mismatch", "Image file header does not match its content."
            )
        width, height = img.size
        if width <= 0 or height <= 0:
            raise ImageValidationError("empty_image", "Image has zero dimensions.")
        if width > MAX_IMAGE_DIMENSION_PX or height > MAX_IMAGE_DIMENSION_PX:
            raise ImageValidationError(
                "image_too_large",
                f"Image dimensions exceed {MAX_IMAGE_DIMENSION_PX} px per side.",
            )
        if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
            raise ImageValidationError("animated_image", "Animated images are not supported.")
        try:
            img.load()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError("invalid_image", "Image data is corrupt.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    cap = max(1, min(max_long_side, hard_ceiling))
    rgb = _to_rgb(img)
    if max(rgb.size) > cap:
        rgb = rgb.resize(_fit_long_side(rgb.size, cap), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if expected_fmt == "JPEG":
        rgb.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), "jpg"
    rgb.save(buf, format="PNG")
    return buf.getvalue(), "png"


def _images_dir(store: SessionStore, session_id: str) -> Path:
    if not store.session_exists(session_id):
        raise SessionNotFoundError(session_id)
    return store.sessions_dir / session_id / IMAGES_DIRNAME


def _normalize_review(raw: Any, image_id: str) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or raw.get("id") != image_id:
        return None
    status = raw.get("status")
    if not isinstance(status, str) or status not in _VALID_STATUSES:
        return None
    ext = raw.get("ext")
    if ext not in ("png", "jpg"):
        ext = "png"
    return {
        "id": image_id,
        "filename": str(raw.get("filename") or "image.png"),
        "question": str(raw.get("question") or ""),
        "status": status,
        "text": raw.get("text") if isinstance(raw.get("text"), str) else None,
        "error": raw.get("error") if isinstance(raw.get("error"), str) else None,
        "created_at": str(raw.get("created_at") or ""),
        "finished_at": raw.get("finished_at") if isinstance(raw.get("finished_at"), str) else None,
        "model": raw.get("model") if isinstance(raw.get("model"), str) else None,
        "ext": ext,
    }


def public_image_review(session_id: str, review: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": review["id"],
        "filename": review["filename"],
        "question": review["question"],
        "status": review["status"],
        "text": review.get("text"),
        "error": review.get("error"),
        "created_at": review["created_at"],
        "finished_at": review.get("finished_at"),
        "model": review.get("model"),
        "image_url": f"/api/sessions/{session_id}/image-reviews/{review['id']}/image",
    }


def list_image_reviews(store: SessionStore, session_id: str) -> list[dict[str, Any]]:
    idir = _images_dir(store, session_id)
    if not idir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in idir.iterdir():
        if entry.suffix != ".json" or not is_valid_image_id(entry.stem):
            continue
        try:
            raw = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        review = _normalize_review(raw, entry.stem)
        if review is not None:
            items.append(review)
    items.sort(key=lambda item: (item["created_at"], item["id"]), reverse=True)
    return items


def get_image_review(store: SessionStore, session_id: str, image_id: str) -> dict[str, Any] | None:
    if not is_valid_image_id(image_id):
        return None
    idir = _images_dir(store, session_id)
    jpath = idir / f"{image_id}.json"
    if not jpath.is_file():
        return None
    try:
        raw = json.loads(jpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _normalize_review(raw, image_id)


def get_image_review_bytes(
    store: SessionStore, session_id: str, image_id: str
) -> tuple[bytes, str] | None:
    review = get_image_review(store, session_id, image_id)
    if review is None:
        return None
    idir = _images_dir(store, session_id)
    ext = review["ext"]
    img_path = idir / f"{image_id}.{ext}"
    if not img_path.is_file():
        return None
    media_type = "image/jpeg" if ext == "jpg" else "image/png"
    return img_path.read_bytes(), media_type


def create_image_review(
    store: SessionStore,
    session_id: str,
    *,
    image_bytes: bytes,
    filename: str,
    question: str = "",
) -> dict[str, Any]:
    cleaned_question = question.strip()
    if len(cleaned_question) > MAX_IMAGE_QUESTION_CHARS:
        raise ImageValidationError(
            "question_too_long",
            f"Question must be {MAX_IMAGE_QUESTION_CHARS} characters or fewer.",
        )
    idir = _images_dir(store, session_id)
    existing = list_image_reviews(store, session_id)
    if len(existing) >= MAX_IMAGE_REVIEWS_PER_SESSION:
        raise MaxImageReviewsError(
            f"A session can have at most {MAX_IMAGE_REVIEWS_PER_SESSION} image reviews."
        )
    scaled_bytes, ext = validate_and_downscale_image(image_bytes)
    ensure_private_dir(idir)
    image_id = secrets.token_hex(8)
    clean_name = Path(filename or f"image.{ext}").name[:120] or f"image.{ext}"
    review: dict[str, Any] = {
        "id": image_id,
        "filename": clean_name,
        "question": cleaned_question,
        "status": "pending",
        "text": None,
        "error": None,
        "created_at": utc_iso(),
        "finished_at": None,
        "model": None,
        "ext": ext,
    }
    atomic_write_bytes(idir / f"{image_id}.{ext}", scaled_bytes)
    atomic_write_json(idir / f"{image_id}.json", review, indent=2)
    return review


def update_image_review(
    store: SessionStore,
    session_id: str,
    image_id: str,
    fields: Mapping[str, Any],
) -> bool:
    if not is_valid_image_id(image_id) or not store.session_exists(session_id):
        return False
    review = get_image_review(store, session_id, image_id)
    if review is None:
        return False
    for key, value in fields.items():
        review[key] = value
    idir = store.sessions_dir / session_id / IMAGES_DIRNAME
    atomic_write_json(idir / f"{image_id}.json", review, indent=2)
    return True


def delete_image_review(store: SessionStore, session_id: str, image_id: str) -> bool:
    if not is_valid_image_id(image_id) or not store.session_exists(session_id):
        return False
    idir = store.sessions_dir / session_id / IMAGES_DIRNAME
    jpath = idir / f"{image_id}.json"
    if not jpath.is_file():
        return False
    with contextlib.suppress(FileNotFoundError):
        jpath.unlink()
    for ext in ("png", "jpg"):
        with contextlib.suppress(FileNotFoundError):
            (idir / f"{image_id}.{ext}").unlink()
    if idir.is_dir():
        _fsync_dir(idir)
    return True


def recover_image_reviews(session_dir: Path) -> bool:
    idir = session_dir / IMAGES_DIRNAME
    if not idir.is_dir():
        return False
    changed = False
    for entry in idir.iterdir():
        if entry.suffix != ".json" or not is_valid_image_id(entry.stem):
            continue
        try:
            raw = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        review = _normalize_review(raw, entry.stem)
        if review is None:
            continue
        if review["status"] in ("pending", "running"):
            review["status"] = "failed"
            review["error"] = "interrupted"
            review["finished_at"] = utc_iso()
            atomic_write_json(entry, review, indent=2)
            changed = True
    return changed
