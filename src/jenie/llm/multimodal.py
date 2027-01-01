"""Multimodal image validation, hashing, resizing, and payload builders."""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_DOCUMENT_EXTENSIONS = SUPPORTED_EXTENSIONS | {".pdf"}
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_PDF_PAGES = 4
DEFAULT_MAX_DIMENSION = 1600

_EXT_TO_FORMAT = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
    ".webp": ("WEBP", "image/webp"),
}


class ImagePrepError(ValueError):
    """Raised when an image cannot be validated or prepared for inference."""


class PreparedImage(BaseModel):
    """Validated, optionally downscaled image ready for Nemotron VL."""

    path: str
    mime_type: str
    width: int
    height: int
    original_width: int
    original_height: int
    size_bytes: int
    sha256_hash: str
    resized: bool
    data_url: str


def compute_file_sha256(path: str | Path) -> str:
    """Compute a stable SHA-256 hex digest for duplicate screenshot detection."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_image(
    image_path: str | Path,
    *,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    max_bytes: int = MAX_FILE_BYTES,
) -> PreparedImage:
    """Validate, hash, orient, downscale if needed, and base64-encode an image."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise ImagePrepError(f"Image file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ImagePrepError(f"Unsupported image format {ext!r}. Allowed: {allowed}")

    file_size = path.stat().st_size
    if file_size == 0:
        raise ImagePrepError(f"Image file is empty: {path}")
    if file_size > max_bytes:
        raise ImagePrepError(
            f"Image file is too large ({file_size / (1024 * 1024):.1f} MB). "
            f"Limit is {max_bytes / (1024 * 1024):.0f} MB."
        )

    sha256_hash = compute_file_sha256(path)
    pil_format, mime_type = _EXT_TO_FORMAT[ext]

    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            original_width, original_height = img.size
            resized = False

            if max(original_width, original_height) > max_dimension:
                img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
                resized = True

            # Preserve alpha only for formats that support it.
            if pil_format == "JPEG" and img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")
            elif img.mode == "P":
                img = img.convert("RGBA" if pil_format in {"PNG", "WEBP"} else "RGB")

            width, height = img.size
            buffer = io.BytesIO()
            save_kwargs: dict[str, Any] = {}
            if pil_format == "JPEG":
                save_kwargs["quality"] = 90
                save_kwargs["optimize"] = True
            elif pil_format == "PNG":
                save_kwargs["optimize"] = True
            img.save(buffer, format=pil_format, **save_kwargs)
            encoded_bytes = buffer.getvalue()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImagePrepError(f"Could not decode image {path}: {exc}") from exc

    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    return PreparedImage(
        path=str(path),
        mime_type=mime_type,
        width=width,
        height=height,
        original_width=original_width,
        original_height=original_height,
        size_bytes=len(encoded_bytes),
        sha256_hash=sha256_hash,
        resized=resized,
        data_url=f"data:{mime_type};base64,{b64}",
    )


def render_pdf_to_images(
    pdf_path: str | Path,
    output_dir: str | Path,
    *,
    max_pages: int = MAX_PDF_PAGES,
    scale: float = 2.0,
) -> list[Path]:
    """Render up to `max_pages` of a PDF into PNG images for Nemotron VL."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ImagePrepError(
            "PDF support requires 'pypdfium2'. Install it with: pip install pypdfium2"
        ) from exc

    src = Path(pdf_path)
    if not src.exists() or not src.is_file():
        raise ImagePrepError(f"PDF file not found: {src}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered: list[Path] = []
    try:
        pdf = pdfium.PdfDocument(str(src))
        try:
            page_count = min(len(pdf), max(1, max_pages))
            for idx in range(page_count):
                page = pdf[idx]
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
                page_out = out_dir / f"{src.stem}_page_{idx + 1}.png"
                pil_img.save(page_out, format="PNG", optimize=True)
                rendered.append(page_out)
                page.close()
        finally:
            pdf.close()
    except Exception as exc:
        raise ImagePrepError(f"Could not render PDF {src.name}: {exc}") from exc

    if not rendered:
        raise ImagePrepError(f"PDF {src.name} contained no renderable pages.")
    return rendered


def build_multimodal_messages(
    prompt: str,
    prepared_image: PreparedImage,
    *,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible vision chat messages for Nebius Token Factory."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": prepared_image.data_url},
                },
            ],
        }
    )
    return messages


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_sample_screenshot(
    output_path: str | Path,
    *,
    variant: str = "assignments",
) -> Path:
    """Generate a clean synthetic screenshot for repeatable tests and demos."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if variant == "unrelated":
        img = Image.new("RGB", (640, 400), color=(238, 245, 250))
        draw = ImageDraw.Draw(img)
        draw.ellipse((200, 90, 440, 330), fill=(96, 165, 250))
        draw.rectangle((40, 330, 600, 380), fill=(52, 211, 153))
        img.save(out, format="PNG")
        return out

    img = Image.new("RGB", (1024, 640), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(34)
    heading_font = _load_font(24)
    body_font = _load_font(21)

    draw.rectangle((0, 0, 1024, 96), fill=(15, 23, 42))
    draw.text((40, 28), "Semester Announcements — Action Required", fill=(248, 250, 252), font=title_font)

    cards = [
        ("1. DBMS Assignment 3", "Deadline: 2027-01-05 (11:59 PM)   |   Priority: High", "Submit ER diagram and SQL normalization queries."),
        ("2. Python Practical Examination", "Date: 2027-01-08 (10:00 AM)   |   Priority: High", "Topics: functions, file I/O, OOP, exception handling."),
        ("3. Mini Project Submission", "Deadline: 2027-01-12   |   Priority: Medium", "Upload GitHub repository link and demo slides."),
        ("4. Optional Reading Group", "Date: TBD (date not finalized yet)", "Notes on modern LLM agents — bring questions."),
    ]

    y = 130
    for title, meta, desc in cards:
        draw.rounded_rectangle((40, y, 984, y + 104), radius=12, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
        draw.text((66, y + 14), title, fill=(15, 23, 42), font=heading_font)
        draw.text((66, y + 48), meta, fill=(185, 28, 28) if "High" in meta else (71, 85, 105), font=body_font)
        draw.text((66, y + 74), desc, fill=(51, 65, 85), font=body_font)
        y += 120

    img.save(out, format="PNG")
    return out
