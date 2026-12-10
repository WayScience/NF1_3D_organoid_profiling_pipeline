"""Tests of the embedding cache."""

import numpy as np
import pandas as pd
import pytest
from image_analysis_3D.file_utils.embedding_cache import cached_embedding


@pytest.fixture
def embed(tmp_path):
    """Run the cache with a cheap fit, and count how often it fits."""
    calls = []

    def fit(matrix):
        calls.append(1)
        return pd.DataFrame(matrix[:, :2], columns=["X1", "X2"])

    def run(features, ids, settings="a"):
        path = tmp_path / "cache" / "embedding.parquet"
        return cached_embedding(features, ids, path, fit, settings), len(calls)

    run.path = tmp_path / "cache" / "embedding.parquet"
    return run


@pytest.fixture
def data():
    values = np.random.default_rng(0).normal(size=(6, 3))
    # an index that is not 0..n, as after a filter
    features = pd.DataFrame(values, columns=list("abc"), index=range(10, 16))
    ids = pd.DataFrame({"patient": "P1", "object": range(6)}, index=features.index)
    return features, ids


def test_second_call_loads_the_same_coordinates(embed, data):
    fitted, _ = embed(*data)
    loaded, n_fits = embed(*data)
    assert n_fits == 1
    pd.testing.assert_frame_equal(fitted, loaded)
    assert loaded.index.equals(data[0].index)


def test_file_can_be_joined_to_the_cells(embed, data):
    embed(*data)
    saved = pd.read_parquet(embed.path)
    assert saved.columns.tolist() == ["patient", "object", "X1", "X2"]
    assert saved["object"].tolist() == data[1]["object"].tolist()


@pytest.mark.parametrize("change", ["value", "feature name", "cells", "settings"])
def test_changed_input_is_fitted_again(embed, data, change):
    features, ids = data
    embed(features, ids)
    settings = "a"
    if change == "value":
        features = features.copy()
        features.iloc[0, 0] += 1e-6
    elif change == "feature name":
        features = features.rename(columns={"a": "z"})
    elif change == "cells":
        ids = ids.assign(object=ids["object"] + 1)
    else:
        settings = "b"
    assert embed(features, ids, settings)[1] == 2
