from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from spotcheck.preprocessing.preprocess import load_rgb, to_array


def preprocess(source):
    """These tests check the pixels before normalization."""
    return to_array(load_rgb(source))


def encode(img, **options):
    """Save an image in memory and return its bytes, like an app upload."""
    buffer = BytesIO()
    img.save(buffer, format="PNG", **options)
    return buffer.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_output_is_always_the_same_format(mode):
    x = preprocess(encode(Image.new(mode, (150, 90))))
    assert x.shape == (128, 128, 3)
    assert x.dtype == np.float32


def test_pixels_are_scaled_to_0_1():
    assert preprocess(encode(Image.new("RGB", (150, 150), "white"))).min() == 1
    assert preprocess(encode(Image.new("RGB", (150, 150), "black"))).max() == 0


def test_channel_order_is_red_green_blue():
    x = preprocess(encode(Image.new("RGB", (150, 150), "red")))
    assert x[64, 64].tolist() == [1, 0, 0]


def test_exif_rotation_is_applied():
    img = Image.new("RGB", (100, 100), "black")
    img.paste("white", (0, 0, 50, 100))          # stored with the left half white
    exif = Image.Exif()
    exif[274] = 6                                # "turn me 90 degrees clockwise"
    x = preprocess(encode(img, exif=exif))
    assert x[:50].min() == 1                     # now the top is white
    assert x[-50:].max() == 0                    # and the bottom is black


def test_path_and_bytes_give_the_same_result(tmp_path):
    noise = np.random.default_rng(0).integers(0, 256, (150, 150, 3), dtype=np.uint8)
    data = encode(Image.fromarray(noise))
    file = tmp_path / "spot.png"
    file.write_bytes(data)
    assert np.array_equal(preprocess(file), preprocess(data))