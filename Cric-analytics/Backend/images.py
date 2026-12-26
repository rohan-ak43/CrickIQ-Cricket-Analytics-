"""Upload validation and decoding."""
import io
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 15 * 1024 * 1024
MAX_DIM = 1080
MIN_SIDE = 64
MAX_PIXELS = 64_000_000

# MPO is the multi-picture JPEG that many phones produce.
FORMATS = {
    "JPEG": ({".jpg", ".jpeg"}, {"image/jpeg", "image/jpg", "image/pjpeg"}),
    "MPO": ({".jpg", ".jpeg"}, {"image/jpeg", "image/jpg", "image/pjpeg", "image/mpo"}),
    "PNG": ({".png"}, {"image/png"}),
    "WEBP": ({".webp"}, {"image/webp"}),
}


class ImageError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _invalid():
    return ImageError(
        400,
        "INVALID_IMAGE",
        "The uploaded file is not a valid image. Please upload a JPG, PNG or WEBP image.",
    )


def decode_image(data: bytes, filename: str, content_type: str) -> np.ndarray:
    if not data:
        raise ImageError(400, "EMPTY_FILE", "The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise ImageError(413, "FILE_TOO_LARGE", "File too large. Maximum size is 15 MB.")

    ext = Path(filename or "").suffix.lower()
    mime = (content_type or "").split(";")[0].strip().lower()
    allowed_ext = set().union(*(e for e, _ in FORMATS.values()))
    allowed_mime = set().union(*(m for _, m in FORMATS.values())) | {"", "application/octet-stream"}
    if (ext and ext not in allowed_ext) or mime not in allowed_mime:
        raise ImageError(415, "UNSUPPORTED_FORMAT", "Only JPG, PNG and WEBP images are supported.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                fmt = img.format
                if fmt not in FORMATS:
                    raise _invalid()
                exts, mimes = FORMATS[fmt]
                if (ext and ext not in exts) or (
                    mime not in ("", "application/octet-stream") and mime not in mimes
                ):
                    raise ImageError(
                        415,
                        "TYPE_MISMATCH",
                        "The file name or type does not match the image contents.",
                    )
                w, h = img.size
                if min(w, h) < MIN_SIDE or w * h > MAX_PIXELS:
                    raise ImageError(
                        422,
                        "INVALID_DIMENSIONS",
                        "Image must be at least 64 px per side and at most 64 megapixels.",
                    )
                img.load()  # fails here on truncated or corrupt data
                rgb = ImageOps.exif_transpose(img).convert("RGB")  # rotate BEFORE resizing
    except ImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageError(422, "INVALID_DIMENSIONS", "Image dimensions are too large.")
    except Exception:
        raise _invalid()

    rgb.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
