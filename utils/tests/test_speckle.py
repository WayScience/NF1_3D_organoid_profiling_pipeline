"""Tests of the speckle score."""

import numpy as np
from image_analysis_3D.image_utils.speckle import speckle_score
from scipy.ndimage import gaussian_filter

RNG = np.random.default_rng(0)
MASK = np.zeros((80, 80), dtype=bool)
MASK[10:70, 10:70] = True
NOISE = RNG.normal(size=MASK.shape)
STRUCTURE = gaussian_filter(RNG.normal(size=MASK.shape), 4)
STRUCTURE /= STRUCTURE.std()


def test_noise_is_near_zero_and_structure_is_near_one():
    assert abs(speckle_score(NOISE, MASK)) < 0.1
    assert speckle_score(STRUCTURE, MASK) > 0.8


def test_score_falls_as_the_signal_gets_dimmer():
    scores = [speckle_score(s * STRUCTURE + NOISE, MASK) for s in (4, 1, 0.25)]
    assert scores == sorted(scores, reverse=True)


def test_offset_and_gain_do_not_change_the_score():
    image = STRUCTURE + NOISE
    np.testing.assert_allclose(
        speckle_score(257 * image + 1000, MASK), speckle_score(image, MASK)
    )


def test_pixels_outside_the_object_are_not_used():
    image = np.where(MASK, NOISE, 1000.0)
    assert speckle_score(image, MASK) == speckle_score(NOISE, MASK)


def test_constant_channel_is_zero_and_tiny_object_is_nan():
    assert speckle_score(np.ones(MASK.shape), MASK) == 0
    tiny = np.zeros_like(MASK)
    tiny[:5, :5] = True
    assert np.isnan(speckle_score(STRUCTURE, tiny))
