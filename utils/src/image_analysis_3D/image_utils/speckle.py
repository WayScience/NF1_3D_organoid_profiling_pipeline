"""Find image channels that are only speckle (camera noise) inside an object."""

import numpy as np


def speckle_score(
    image: np.ndarray, mask: np.ndarray, lag: int = 2, min_pairs: int = 100
) -> float:
    """Correlation between pixels of one object that are ``lag`` pixels apart, in a 2D slice.

    Real structure is wider than ``lag`` pixels, so these pixels have similar values and the
    score is near 1. Noise is different in every pixel, so the score of a channel with no
    visible signal is near 0. The score does not depend on the camera offset or gain.

    Parameters
    ----------
    image : np.ndarray
        2D image of one channel.
    mask : np.ndarray
        2D boolean mask of the object. Only pairs with both pixels in the mask are used.
    lag : int
        Distance between the two pixels.
    min_pairs : int
        With fewer pairs than this in x or in y, the object is too small to score.

    Returns
    -------
    float
        Mean of the correlations in y and x. 0 when the object has one constant value
        (no signal), and NaN when it is too small to score.
    """
    image = np.asarray(image, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    scores = []
    for first, second in (
        (np.s_[:-lag, :], np.s_[lag:, :]),
        (np.s_[:, :-lag], np.s_[:, lag:]),
    ):
        pairs = mask[first] & mask[second]
        if pairs.sum() < min_pairs:
            return np.nan
        a, b = image[first][pairs], image[second][pairs]
        constant = a.std() == 0 or b.std() == 0
        scores.append(0.0 if constant else np.corrcoef(a, b)[0, 1])
    return float(np.mean(scores))
