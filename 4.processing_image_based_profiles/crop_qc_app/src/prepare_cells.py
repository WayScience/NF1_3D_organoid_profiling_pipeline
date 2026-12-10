"""Make the table of cells for the crop QC app: metadata, QC flags, UMAP and PCA.

The cells, features and UMAP settings are the same as in ``7b.qc_summary_all_patients``
(all patients pooled, full feature set, standardized, every cell passed or failed).
The PCA is fitted on the same standardized matrix. Run this again after 7a. The UMAP and PCA are
loaded from ``data/embeddings`` (shared with 7b), and fitted only when the cells or features change.
"""

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from paths import (
    CACHE_DIR,
    CELLS_PATH,
    EMBEDDING_DIR,
    EMBEDDING_SETS_PATH,
    SOURCES_PATH,
    default_data_dir,
)

from image_analysis_3D.file_utils.embedding_cache import (  # isort: skip (needs paths)
    cached_embedding,
    cached_umap,
)
from image_analysis_3D.file_utils.qc_flags import QC_FILTERS  # isort: skip

from embedding_sets import (  # isort: skip
    FIGURE_DIR,
    clean,
    describe_set,
    fit_pca,
    make_embedding_sets,
    save_pngs,
)

# NF0037_T1_CQ1 is NF0037_T1 imaged again on another microscope (excluded in 7b too)
EXCLUDE_PATIENTS = ["NF0037_T1_CQ1"]
RANDOM_STATE = 0
BOUND_COLUMNS = [
    f"Metadata_Location_{compartment}_{bound}{axis}"
    for compartment in ("Cell", "Nuclei")
    for axis in "ZYX"
    for bound in ("Min", "Max")
]
CELL_ID_COLUMNS = [
    "Metadata_patient",
    "Metadata_Experiment_WellFOV",
    "Metadata_Object_ObjectID",
]
KEEP_COLUMNS = [
    "Metadata_Experiment_WellFOV",
    "Metadata_Object_ObjectID",
    "Metadata_Experiment_Treatment",
    "Metadata_Biology_TumorType",
    "Metadata_Microscopy_XResolutionUm",
    *BOUND_COLUMNS,
]


def find_profiles(data_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    return {
        path.parents[2].name: path
        for path in sorted(
            data_dir.glob(
                "*/image_based_profiles/4.qc_profiles/sc_flagged_outliers.parquet"
            )
        )
        if path.parents[2].name not in EXCLUDE_PATIENTS
    }


def source_state(profile_paths: dict[str, pathlib.Path]) -> dict[str, list[int]]:
    """Size and modification time of every profile, to notice when 7a ran again."""
    return {
        patient: [path.stat().st_size, int(path.stat().st_mtime)]
        for patient, path in profile_paths.items()
    }


def load_profiles(profile_paths: dict[str, pathlib.Path]) -> pd.DataFrame:
    schemas = {p: pq.read_schema(path).names for p, path in profile_paths.items()}
    shared = set.intersection(*(set(names) for names in schemas.values()))
    first = next(iter(schemas.values()))
    columns = [c for c in first if c in shared and not c.startswith("__")]
    frames = []
    for patient, path in profile_paths.items():
        print(f"Reading {patient}", flush=True)
        flags = [c for c in QC_FILTERS if c in schemas[patient]]
        features = [c for c in columns if c not in QC_FILTERS]
        frame = pq.read_table(path, columns=features + flags).to_pandas()
        frame[flags] = frame[flags].fillna(False)
        # a filter that did not run for this patient is missing, not False
        frame = frame.assign(
            Metadata_patient=patient,
            **{c: pd.NA for c in QC_FILTERS if c not in flags},
        )
        frames.append(frame.astype({c: "boolean" for c in QC_FILTERS}))
    df = pd.concat(frames, ignore_index=True)
    no_metadata = df["Metadata_Experiment_Treatment"].isna()
    print(f"Dropped {no_metadata.sum()} of {len(df)} rows with no metadata")
    return df.loc[~no_metadata].reset_index(drop=True)


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """The features of the 7b UMAP. Keep this the same as in 7b, so both use one cached UMAP."""
    columns = [
        c
        for c in df.columns
        if not c.startswith("Metadata") and pd.api.types.is_numeric_dtype(df[c])
    ]
    features = df[columns].replace([np.inf, -np.inf], np.nan)
    features = features.loc[:, features.isna().mean() < 0.05]
    features = features.fillna(features.median())
    features = features.loc[:, features.std() > 0]
    print(f"Embedding {features.shape[0]} cells x {features.shape[1]} features")
    return features


def describe_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the columns of the app, and add the QC result and a unique key for each cell."""
    flags = list(QC_FILTERS)
    cells = df[["Metadata_patient", *KEEP_COLUMNS, *flags]].copy()
    cells[flags] = cells[flags].astype("boolean")
    flagged = cells[flags].fillna(False).astype(bool)
    n_flags = flagged.sum(axis=1)
    cells["qc_result"] = np.select(
        [n_flags == 0, n_flags > 1],
        ["passed", "more than one filter"],
        default=flagged.idxmax(axis=1).map(QC_FILTERS),
    )
    return cells


def add_keys(cells: pd.DataFrame) -> pd.DataFrame:
    """Drop the cells that cannot be cropped, and add ``cell_key``.

    The key has the bounding boxes, so a label or a cached crop is never used for another
    object that gets the same object ID after a new segmentation.
    """
    can_crop = cells[["Metadata_Object_ObjectID", *BOUND_COLUMNS]].notna().all(axis=1)
    print(f"Dropped {(~can_crop).sum()} cells with no object ID or bounding box")
    cells = cells.loc[can_crop].reset_index(drop=True)
    integer_columns = ["Metadata_Object_ObjectID", *BOUND_COLUMNS]
    cells[integer_columns] = cells[integer_columns].astype(int)
    bounds = cells[BOUND_COLUMNS].astype(str).agg("-".join, axis=1)
    cells["cell_key"] = (
        cells["Metadata_patient"]
        + "|"
        + cells["Metadata_Experiment_WellFOV"].astype(str)
        + "|"
        + cells["Metadata_Object_ObjectID"].astype(str)
        + "|"
        + bounds
    )
    if cells["cell_key"].duplicated().any():
        raise ValueError("Some cells are in the profiles more than once")
    return cells


def pre_qc_dmso_set(
    features: pd.DataFrame, cells: pd.DataFrame, ids: pd.DataFrame, refit: bool
) -> pd.DataFrame:
    """UMAP and PCA of the DMSO cells before QC (passed and failed), on the 7a features."""
    name = "raw_dmso_with_sarco"
    dmso = (cells["Metadata_Experiment_Treatment"] == "DMSO").to_numpy()
    subset = clean(features.loc[dmso]).reset_index(drop=True)
    subset_ids = ids.loc[dmso].reset_index(drop=True)
    print(f"{describe_set(name)}: {subset.shape[0]} cells x {subset.shape[1]} features")
    paths = {kind: EMBEDDING_DIR / f"{kind}_{name}.parquet" for kind in ("umap", "pca")}
    if refit:
        for path in paths.values():
            path.unlink(missing_ok=True)
    return pd.concat(
        [
            subset_ids,
            cached_umap(subset, subset_ids, paths["umap"], RANDOM_STATE),
            cached_embedding(
                subset,
                subset_ids,
                paths["pca"],
                fit_pca,
                f"pca 2, random_state={RANDOM_STATE}",
            ),
            cells.loc[dmso, ["Metadata_Experiment_Treatment", "qc_result"]].reset_index(
                drop=True
            ),
        ],
        axis=1,
    )


def save_embedding_sets(
    data_dir: pathlib.Path,
    cells: pd.DataFrame,
    refit: bool,
    extra_sets: dict[str, pd.DataFrame] | None = None,
) -> None:
    """Embeddings of the subsets, by cell_key, for the app; and their PNGs."""
    keys = cells[[*CELL_ID_COLUMNS, "cell_key"]].astype(
        {"Metadata_Experiment_WellFOV": str, "Metadata_Object_ObjectID": float}
    )
    frames = []
    tumor_types = cells.groupby("Metadata_patient")[
        "Metadata_Biology_TumorType"
    ].first()
    all_sets = {**(extra_sets or {}), **make_embedding_sets(data_dir, cells, refit)}
    for name, coordinates in all_sets.items():
        coordinates = coordinates.assign(
            Metadata_Biology_TumorType=coordinates["Metadata_patient"].map(tumor_types)
        )
        umap_file = EMBEDDING_DIR / f"umap_{name}.parquet"
        newest_png = max(
            (p.stat().st_mtime for p in FIGURE_DIR.glob(f"*_{name}_by_*.png")),
            default=0,
        )
        no_tumor_png = not (FIGURE_DIR / f"umap_{name}_by_tumor_type.png").exists()
        if newest_png < umap_file.stat().st_mtime or refit or no_tumor_png:
            print(f"Saving the PNGs of {name}", flush=True)
            save_pngs(name, coordinates)
        merged = coordinates.astype(
            {"Metadata_Experiment_WellFOV": str, "Metadata_Object_ObjectID": float}
        ).merge(keys, on=CELL_ID_COLUMNS, how="inner")
        frames.append(
            merged[
                [
                    "cell_key",
                    "UMAP1",
                    "UMAP2",
                    "PC1",
                    "PC2",
                    "PC1_variance",
                    "PC2_variance",
                ]
            ].assign(set=name)
        )
    if frames:
        temporary = EMBEDDING_SETS_PATH.with_suffix(".tmp")
        pd.concat(frames, ignore_index=True).to_parquet(temporary, index=False)
        temporary.replace(EMBEDDING_SETS_PATH)
        print(f"Saved {len(frames)} embedding sets; PNGs in {FIGURE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=default_data_dir())
    parser.add_argument(
        "--refit", action="store_true", help="fit the UMAP and PCA again"
    )
    parser.add_argument(
        "--no-subsets",
        action="store_true",
        help="skip the UMAP and PCA of the QC-passed subsets (normalized profiles)",
    )
    args = parser.parse_args()

    profile_paths = find_profiles(args.data_dir)
    if not profile_paths:
        raise SystemExit(f"No sc_flagged_outliers.parquet in {args.data_dir}. Run 7a.")
    sources = source_state(profile_paths)
    df = load_profiles(profile_paths)
    features = select_features(df)
    cells = describe_cells(df)
    ids = df[CELL_ID_COLUMNS]
    del df

    umap_path = EMBEDDING_DIR / "umap_all_cells.parquet"
    pca_path = EMBEDDING_DIR / "pca_all_cells.parquet"
    if args.refit:
        umap_path.unlink(missing_ok=True)
        pca_path.unlink(missing_ok=True)
    embeddings = [
        cached_umap(features, ids, umap_path, RANDOM_STATE),
        cached_embedding(
            features, ids, pca_path, fit_pca, f"pca 2, random_state={RANDOM_STATE}"
        ),
    ]
    cells = pd.concat([cells, *embeddings], axis=1)
    extra_sets = (
        {}
        if args.no_subsets
        else {"raw_dmso_with_sarco": pre_qc_dmso_set(features, cells, ids, args.refit)}
    )

    cells = add_keys(cells)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CELLS_PATH.with_suffix(".tmp")
    cells.to_parquet(temporary, index=False)
    temporary.replace(CELLS_PATH)
    if not args.no_subsets:
        save_embedding_sets(args.data_dir, cells, args.refit, extra_sets)
    SOURCES_PATH.write_text(json.dumps(sources, indent=2))
    print(f"Saved {len(cells)} cells to {CELLS_PATH}")


if __name__ == "__main__":
    main()
