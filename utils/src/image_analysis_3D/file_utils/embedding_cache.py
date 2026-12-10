"""Save embeddings (UMAP, PCA) to parquet, and fit them again only when the features change.

Each file has one row per cell: the columns that identify the cell, then the coordinates.
Load one with ``pd.read_parquet(path)`` and merge it on the identifying columns.
"""

import hashlib
import pathlib
from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SIGNATURE_KEY = b"embedding_signature"


def embedding_signature(
    features: pd.DataFrame, ids: pd.DataFrame, settings: str
) -> str:
    """Identifies an embedding: the cells, the feature names and values, and the settings."""
    digest = hashlib.sha256(settings.encode())
    digest.update("\n".join(map(str, features.columns)).encode())
    digest.update(ids.astype(str).to_csv(index=False).encode())
    digest.update(np.ascontiguousarray(features.to_numpy(dtype=np.float64)).tobytes())
    return digest.hexdigest()


def cached_embedding(
    features: pd.DataFrame,
    ids: pd.DataFrame,
    path: pathlib.Path,
    fit: Callable[[np.ndarray], pd.DataFrame],
    settings: str,
) -> pd.DataFrame:
    """Load an embedding, or fit and save it when the file is missing or out of date.

    Parameters
    ----------
    features : pd.DataFrame
        Features without missing values, before standardization. One row per cell.
    ids : pd.DataFrame
        Columns that identify each cell, in the same row order as ``features``.
    path : pathlib.Path
        Parquet file of the embedding. It is replaced when the features, cells or settings change.
    fit : Callable[[np.ndarray], pd.DataFrame]
        Takes the standardized features and returns the coordinates, one named column each.
    settings : str
        Describes ``fit``. Change it when ``fit`` changes, so old files are not used.

    Returns
    -------
    pd.DataFrame
        The coordinates, with the index of ``features``.
    """
    path = pathlib.Path(path)
    ids = ids.reset_index(drop=True)
    signature = embedding_signature(features, ids, settings)
    if path.exists():
        saved_signature = (pq.read_schema(path).metadata or {}).get(SIGNATURE_KEY, b"")
        if saved_signature.decode() == signature:
            print(f"Loaded {path.name} from the cache", flush=True)
            coordinates = pd.read_parquet(path).drop(columns=list(ids.columns))
            return coordinates.set_axis(features.index)

    from sklearn.preprocessing import StandardScaler

    print(f"Fitting {path.name} (this can take a few minutes)", flush=True)
    coordinates = fit(StandardScaler().fit_transform(features).astype(np.float32))
    table = pa.Table.from_pandas(
        pd.concat([ids, coordinates.reset_index(drop=True)], axis=1),
        preserve_index=False,
    )
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), SIGNATURE_KEY: signature.encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pq.write_table(table, temporary)
    temporary.replace(path)
    return coordinates.set_axis(features.index)


def cached_umap(
    features: pd.DataFrame,
    ids: pd.DataFrame,
    path: pathlib.Path,
    random_state: int = 0,
) -> pd.DataFrame:
    """``UMAP1`` and ``UMAP2`` of the standardized features. See ``cached_embedding``."""

    def fit(matrix: np.ndarray) -> pd.DataFrame:
        import umap

        embedding = umap.UMAP(random_state=random_state).fit_transform(matrix)
        return pd.DataFrame(embedding, columns=["UMAP1", "UMAP2"])

    return cached_embedding(
        features, ids, path, fit, f"umap defaults, random_state={random_state}"
    )
