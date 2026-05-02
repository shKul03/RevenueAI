"""
Document OCR module for insurance claim validation.
Primary: PaddleOCR (deep learning, handles orientation)
Fallback: pytesseract (classical OCR)
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image

try:
    from paddleocr import PaddleOCR

    _paddle = PaddleOCR(lang="en", use_textline_orientation=True, show_log=False)
    PADDLE_AVAILABLE = True
except Exception:
    _paddle = None
    PADDLE_AVAILABLE = False


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _result(text: str, engine: str, success: bool = True, error: str | None = None) -> dict[str, Any]:
    return {
        "text": text,
        "engine": engine,
        "success": success,
        "error": error,
    }


def _extract_pdf_text(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception:
        return ""

    try:
        reader = PdfReader(BytesIO(file_bytes))
        page_text = [page.extract_text() or "" for page in reader.pages[:3]]
        return "\n".join(part.strip() for part in page_text if part.strip()).strip()
    except Exception:
        return ""


def _pdf_first_page_to_rgb(file_bytes: bytes) -> np.ndarray | None:
    try:
        from pdf2image import convert_from_bytes
    except Exception:
        return None

    try:
        pages = convert_from_bytes(file_bytes, first_page=1, last_page=1)
    except Exception:
        return None

    if not pages:
        return None
    return np.array(pages[0].convert("RGB"))


def _image_bytes_to_rgb(file_bytes: bytes) -> np.ndarray | None:
    array = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _run_paddle(rgb_image: np.ndarray) -> str:
    if not PADDLE_AVAILABLE or _paddle is None:
        return ""

    try:
        raw_result = _paddle.ocr(rgb_image, cls=True)
    except TypeError:
        raw_result = _paddle.ocr(rgb_image)
    except Exception:
        return ""

    lines: list[str] = []
    for page in raw_result or []:
        for item in page or []:
            try:
                text = str(item[1][0]).strip()
                confidence = float(item[1][1])
            except Exception:
                continue
            if text and confidence >= 0.5:
                lines.append(text)
    return "\n".join(lines).strip()


def _run_tesseract(rgb_image: np.ndarray) -> str:
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    image = Image.fromarray(gray)
    return pytesseract.image_to_string(image).strip()


def _ocr_rgb_image(rgb_image: np.ndarray) -> dict[str, Any]:
    text = _run_paddle(rgb_image)
    if len(text.strip()) >= 10:
        return _result(text=text, engine="paddle")

    try:
        fallback_text = _run_tesseract(rgb_image)
    except Exception as exc:
        return _result(
            text=text,
            engine="paddle" if PADDLE_AVAILABLE else "tesseract",
            success=False,
            error=f"OCR failed: {exc}",
        )

    return _result(text=fallback_text, engine="tesseract", success=True, error=None)


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """
    Extract text from uploaded file bytes.
    Handles: PDF, PNG, JPG, JPEG, TIFF
    Returns: {text: str, engine: str, success: bool, error: str|None}
    """
    suffix = Path(filename or "").suffix.lower()

    if suffix == ".pdf":
        pdf_text = _extract_pdf_text(file_bytes)
        if len(pdf_text.strip()) > 50:
            return _result(text=pdf_text, engine="pypdf")

        rgb_image = _pdf_first_page_to_rgb(file_bytes)
        if rgb_image is None:
            return _result(
                text=pdf_text,
                engine="pypdf",
                success=False,
                error="This PDF does not contain enough selectable text. Please upload the first page as an image.",
            )
        return _ocr_rgb_image(rgb_image)

    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        return _result(
            text="",
            engine="tesseract",
            success=False,
            error="Unsupported file type. Upload a PDF, PNG, JPG, JPEG, or TIFF file.",
        )

    rgb_image = _image_bytes_to_rgb(file_bytes)
    if rgb_image is None:
        return _result(
            text="",
            engine="tesseract",
            success=False,
            error="Could not read the image. Please upload a clear PDF, PNG, JPG, JPEG, or TIFF file.",
        )

    return _ocr_rgb_image(rgb_image)
