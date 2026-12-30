import numpy as np
import pytest

from spotcheck.preprocessing.augment import (
    STEPS, augment, horizontal_flip, perspective_coefficients, warp)

x = np.random.default_rng(0).random((128, 128, 3), dtype=np.float32)
FUNCTIONS = [step for step, _ in STEPS] + [augment]


@pytest.mark.parametrize("function", FUNCTIONS)
def test_output_is_still_a_valid_image(function):
    before = x.copy()
    for seed in range(20):
        y = function(x, np.random.default_rng(seed))
        assert y.shape == x.shape and y.dtype == np.float32
        assert y.min() >= 0 and y.max() <= 1
    assert np.array_equal(x, before)                     # the input is not changed


@pytest.mark.parametrize("function", FUNCTIONS)
def test_same_seed_gives_the_same_image(function):
    a, b = (function(x, np.random.default_rng(7)) for _ in range(2))
    assert np.array_equal(a, b)


def test_flip_swaps_left_and_right():
    assert np.array_equal(horizontal_flip(x, None)[:, 0], x[:, -1])


def test_warp_never_shows_black_corners():
    white = np.ones_like(x)
    assert all(warp(white, np.random.default_rng(s)).min() == 1 for s in range(200))


def test_unmoved_corners_change_nothing():
    corners = [[0, 0], [128, 0], [128, 128], [0, 128]]
    assert np.allclose(perspective_coefficients(corners, corners),
                       [1, 0, 0, 0, 1, 0, 0, 0])