import io
import pytest
from PIL import Image
from conftest import image_bytes
from images import ImageError, MAX_BYTES, decode_image


def code(data, name="a.jpg", mime="image/jpeg"):
    with pytest.raises(ImageError) as e:
        decode_image(data, name, mime)
    return e.value.code


def test_rejections():
    jpg = image_bytes()
    assert code(b"") == "EMPTY_FILE"
    assert code(b"%PDF-1.4", "a.pdf", "application/pdf") == "UNSUPPORTED_FORMAT"
    assert code(b"%PDF-1.4") == "INVALID_IMAGE"
    assert code(b"not an image") == "INVALID_IMAGE"
    assert code(jpg[:len(jpg) // 2]) == "INVALID_IMAGE"
    assert code(image_bytes("PNG")) == "TYPE_MISMATCH"
    assert code(jpg, "a.jpg", "text/plain") == "UNSUPPORTED_FORMAT"
    assert code(image_bytes("GIF"), "a.jpg") == "INVALID_IMAGE"
    assert code(image_bytes(size=(20, 20))) == "INVALID_DIMENSIONS"
    assert code(b"0" * (MAX_BYTES + 1)) == "FILE_TOO_LARGE"


@pytest.mark.parametrize("fmt,name,mime", [
    ("JPEG", "a.jpeg", "image/jpeg"),
    ("PNG", "a.png", "image/png"),
    ("WEBP", "a.webp", "image/webp"),
    ("JPEG", "blob", "application/octet-stream"),
])
def test_accepted(fmt, name, mime):
    assert decode_image(image_bytes(fmt), name, mime).shape == (600, 400, 3)


# EXIF orientation -> transform that produces the stored pixels from the upright image
T = Image.Transpose
STORED = {
    1: None, 2: T.FLIP_LEFT_RIGHT, 3: T.ROTATE_180, 4: T.FLIP_TOP_BOTTOM,
    5: T.TRANSPOSE, 6: T.ROTATE_90, 7: T.TRANSVERSE, 8: T.ROTATE_270,
}


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif(orientation):
    upright = Image.new("RGB", (200, 320), "black")
    upright.paste((255, 0, 0), (0, 0, 80, 80))  # red marker, top left
    stored = upright.transpose(STORED[orientation]) if STORED[orientation] is not None else upright
    exif = Image.Exif()
    exif[274] = orientation
    buf = io.BytesIO()
    stored.save(buf, "JPEG", exif=exif, quality=95)
    out = decode_image(buf.getvalue(), "a.jpg", "image/jpeg")
    assert out.shape == (320, 200, 3)
    assert out[40, 40, 2] > 200 and out[280, 160, 2] < 40
