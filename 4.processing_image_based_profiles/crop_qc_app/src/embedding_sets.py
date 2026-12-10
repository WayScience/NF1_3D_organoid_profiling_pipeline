"""UMAP and PCA of the cells that pass QC, for subsets of the cells and two feature sets.

Feature sets, both from step 8 (``5.normalized_profiles/sc_norm.parquet`` of each patient):

- ``norm``: every normalized feature that all patients have
- ``fs``: only the features that step 11 keeps when it selects features on all patients pooled
  (``all_patient_profiles/1.feature_selected_profiles/sc_norm_fs_profiles.parquet``). The step 9
  profiles of each patient keep different features, so they cannot be pooled.

Cells: the cells of the step 8 profiles that pass the automatic QC of the current 7a flags,
with all treatments or only DMSO, and with or without SARCO219_T2. Each set is standardized
and embedded on its own. Coordinates are cached in ``data/embeddings`` and PNGs are saved to
``figures/crop_qc_embeddings``.
"""

import itertools
import pathlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from paths import EMBEDDING_DIR, STAGE_DIR  # isort: skip (sets sys.path)

from image_analysis_3D.file_utils.embedding_cache import (  # isort: skip
    cached_embedding,
    cached_umap,
)

FIGURE_DIR = STAGE_DIR / "figures" / "crop_qc_embeddings"
ID_COLUMNS = [
    "Metadata_patient",
    "Metadata_Experiment_WellFOV",
    "Metadata_Object_ObjectID",
]
FEATURE_SETS = {
    # made in prepare_cells.py from the 7a profiles: every cell, before QC
    "raw": "7a features, before QC (passed and failed cells)",
    "norm": "normalized features (step 8)",
    "fs": "feature-selected features (step 11, pooled)",
}
TREATMENT_SETS = {"all": "all treatments", "dmso": "DMSO only"}
SARCO = "SARCO219_T2"
PATIENT_SETS = {"with_sarco": f"with {SARCO}", "no_sarco": f"without {SARCO}"}
POOLED_FS_PATH = (
    "all_patient_profiles/1.feature_selected_profiles/sc_norm_fs_profiles.parquet"
)
# the QC colors of 7b and the app
QC_COLORS = {
    "passed": "#1f77b4",
    "debris": "#b01e5b",
    "small nucleus": "#f47230",
    "large nucleus": "#00b894",
    "high mass displacement": "#f2a600",
    "more than one filter": "#6a4ce2",
    "missing values": "#ee7fac",
    "no / low-contrast nucleus": "#7f7f7f",
    "speckly channels": "#8c564b",
}
# matplotlib tab20 then tab20b: the colors of the app and 7b
PALETTE = [
    "#" + c
    for c in (
        "1f77b4 ff7f0e 2ca02c d62728 9467bd 8c564b e377c2 7f7f7f bcbd22 17becf "
        "aec7e8 ffbb78 98df8a ff9896 c5b0d5 c49c94 f7b6d2 c7c7c7 dbdb8d 9edae5 "
        "393b79 5254a3 6b6ecf 9c9ede 637939 8ca252 b5cf6b cedb9c 8c6d31 bd9e39 "
        "e7ba52 e7cb94 843c39 ad494a d6616b e7969c 7b4173 a55194 ce6dbd de9ed6"
    ).split()
]


def set_names() -> list[str]:
    return [
        "_".join(parts)
        for parts in itertools.product(FEATURE_SETS, TREATMENT_SETS, PATIENT_SETS)
    ]


def describe_set(name: str) -> str:
    features, treatments, *patients = name.split("_")
    cells = "All cells" if features == "raw" else "QC passed"
    return (
        f"{cells}, {TREATMENT_SETS[treatments]}, {PATIENT_SETS['_'.join(patients)]}: "
        f"{FEATURE_SETS[features]}"
    )


def load_normalized(data_dir: pathlib.Path, patients: list[str]) -> pd.DataFrame:
    """The step 8 profiles of the patients, with the features that every patient has."""
    paths = {
        patient: data_dir
        / patient
        / "image_based_profiles/5.normalized_profiles/sc_norm.parquet"
        for patient in patients
    }
    missing = [p for p, path in paths.items() if not path.exists()]
    if missing:
        print(f"WARNING: no step 8 profiles for {missing}; they are left out")
    paths = {p: path for p, path in paths.items() if path.exists()}
    schemas = {p: pq.read_schema(path) for p, path in paths.items()}
    features = set.intersection(
        *(
            {
                f.name
                for f in schema
                if not f.name.startswith("Metadata")
                and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
            }
            for schema in schemas.values()
        )
    )
    columns = ID_COLUMNS[1:] + ["Metadata_Experiment_Treatment"] + sorted(features)
    frames = []
    for patient, path in paths.items():
        print(f"Reading the step 8 profile of {patient}", flush=True)
        frames.append(
            pq.read_table(path, columns=columns)
            .to_pandas()
            .assign(Metadata_patient=patient)
        )
    return pd.concat(frames, ignore_index=True)


def pooled_fs_features(data_dir: pathlib.Path) -> list[str] | None:
    path = data_dir / POOLED_FS_PATH
    if not path.exists():
        print(
            f"WARNING: {path} does not exist (run step 11): no feature-selected embeddings"
        )
        return None
    return [c for c in pq.read_schema(path).names if not c.startswith("Metadata")]


def clean(features: pd.DataFrame) -> pd.DataFrame:
    """The same cleaning as the other embeddings: no infinite values, few missing, no constants."""
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.loc[:, features.isna().mean() < 0.05]
    features = features.fillna(features.median())
    return features.loc[:, features.std() > 0]


def fit_pca(matrix: np.ndarray) -> pd.DataFrame:
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=0)
    result = pd.DataFrame(pca.fit_transform(matrix), columns=["PC1", "PC2"])
    result["PC1_variance"], result["PC2_variance"] = pca.explained_variance_ratio_
    return result


def make_embedding_sets(
    data_dir: pathlib.Path, cells: pd.DataFrame, refit: bool = False
) -> dict[str, pd.DataFrame]:
    """Coordinates of each set, one row per cell of the set: ID columns, UMAP1/2, PC1/2."""
    passed = cells.loc[cells["qc_result"] == "passed", ID_COLUMNS].astype(
        {"Metadata_Experiment_WellFOV": str, "Metadata_Object_ObjectID": float}
    )
    profiles = load_normalized(data_dir, sorted(cells["Metadata_patient"].unique()))
    profiles = profiles.astype(
        {"Metadata_Experiment_WellFOV": str, "Metadata_Object_ObjectID": float}
    )
    n_profiles = len(profiles)
    profiles = profiles.merge(passed, on=ID_COLUMNS, how="inner")
    print(
        f"{len(profiles)} of {n_profiles} cells of the step 8 profiles pass the current QC "
        f"({len(passed)} cells pass in the app table)"
    )
    fs_features = pooled_fs_features(data_dir)
    feature_columns = {
        "norm": [c for c in profiles.columns if not c.startswith("Metadata")],
        "fs": [c for c in (fs_features or []) if c in profiles.columns] or None,
    }
    sets = {}
    for name in set_names():
        features_name, treatments, *patients = name.split("_")
        columns = feature_columns.get(features_name)
        if columns is None:
            continue
        rows = pd.Series(True, index=profiles.index)
        if treatments == "dmso":
            rows &= profiles["Metadata_Experiment_Treatment"] == "DMSO"
        if patients == ["no", "sarco"]:
            rows &= profiles["Metadata_patient"] != SARCO
        subset = profiles.loc[rows].reset_index(drop=True)
        features = clean(subset[columns])
        print(
            f"{describe_set(name)}: {features.shape[0]} cells x {features.shape[1]} features"
        )
        paths = {
            kind: EMBEDDING_DIR / f"{kind}_{name}.parquet" for kind in ("umap", "pca")
        }
        if refit:
            for path in paths.values():
                path.unlink(missing_ok=True)
        ids = subset[ID_COLUMNS]
        sets[name] = pd.concat(
            [
                ids,
                cached_umap(features, ids, paths["umap"]),
                cached_embedding(
                    features, ids, paths["pca"], fit_pca, "pca 2, random_state=0"
                ),
                subset[["Metadata_Experiment_Treatment"]],
            ],
            axis=1,
        )
    return sets


def save_pngs(name: str, coordinates: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    color_by = {"patient": "Metadata_patient"}
    if "Metadata_Biology_TumorType" in coordinates:
        color_by["tumor type"] = "Metadata_Biology_TumorType"
    if not name.split("_")[1] == "dmso":
        color_by["treatment"] = "Metadata_Experiment_Treatment"
    if "qc_result" in coordinates:
        color_by["QC result"] = "qc_result"
    variance = coordinates[["PC1_variance", "PC2_variance"]].iloc[0] * 100
    axes_of = {
        "umap": (["UMAP1", "UMAP2"], ["UMAP 1", "UMAP 2"]),
        "pca": (
            ["PC1", "PC2"],
            [f"PC1 ({variance.iloc[0]:.1f}%)", f"PC2 ({variance.iloc[1]:.1f}%)"],
        ),
    }
    # random drawing order, so no group is always on top
    shuffled = coordinates.sample(frac=1, random_state=0)
    for (kind, (columns, titles)), (by, column) in itertools.product(
        axes_of.items(), color_by.items()
    ):
        values = sorted(shuffled[column].astype(str).unique())
        colors = dict(zip(values, PALETTE + ["#555555"] * len(values)))
        if column == "qc_result":
            colors = {v: QC_COLORS.get(v, "#555555") for v in values}
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        ax.scatter(
            shuffled[columns[0]],
            shuffled[columns[1]],
            c=shuffled[column].astype(str).map(colors),
            s=3,
            alpha=0.6,
            linewidths=0,
            rasterized=True,
        )
        counts = shuffled[column].astype(str).value_counts()
        handles = [
            plt.Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color=colors[v],
                label=f"{v} ({counts[v]})",
            )
            for v in values
        ]
        ax.legend(
            handles=handles,
            title=by,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            frameon=False,
            fontsize=8,
            ncol=1 if len(values) <= 24 else 2,
        )
        ax.set(xlabel=titles[0], ylabel=titles[1])
        ax.set_title(
            f"{describe_set(name)}\n{len(shuffled)} cells, colored by {by}", fontsize=10
        )
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.savefig(
            FIGURE_DIR / f"{kind}_{name}_by_{by.replace(' ', '_')}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)
