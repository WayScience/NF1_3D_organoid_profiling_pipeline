#!/usr/bin/env python
# coding: utf-8

# # 8. Normalization
#
# ## Purpose
# Normalize per-patient profiles using **MAD_robustize** (Median Absolute Deviation
# robust z-score), fitting on DMSO-treated samples that passed QC as the reference
# population. Normalization is applied independently to each of the six profile types.
#
# This is **step 8 of Stage 4 (image-based profiling)**. It runs once per patient
# and must follow `7a.single_cell_qc.ipynb`.
#
# ## Inputs
#
# | File | Stage |
# |---|---|
# | `4.qc_profiles/sc_flagged_outliers.parquet` | post-QC hand-crafted SC |
# | `3.annotated_profiles/organoid_anno.parquet` | hand-crafted organoid (no QC step) |
# | `4.qc_profiles/sammed_sc_flagged_outliers.parquet` | deep-learning SC (SAMMed3D), flags from 7a |
# | `3.annotated_profiles/sammed_organoid_anno.parquet` | deep-learning organoid (SAMMed3D, no QC step) |
# | `4.qc_profiles/nucleocentric_sammed_flagged_outliers.parquet` | deep-learning nucleocentric (SAMMed3D), flags from 7a |
# | `4.qc_profiles/nucleocentric_morphem_flagged_outliers.parquet` | deep-learning nucleocentric (morphem), flags from 7a |
#
# ## Outputs
#
# Six normalized parquets in `data/{patient}/image_based_profiles/5.normalized_profiles/`:
#
# | File | Content |
# |---|---|
# | `sc_norm.parquet` | Normalized hand-crafted SC profiles |
# | `organoid_norm.parquet` | Normalized hand-crafted organoid profiles |
# | `sammed_sc_norm.parquet` | Normalized SAMMed3D SC profiles |
# | `sammed_organoid_norm.parquet` | Normalized SAMMed3D organoid profiles |
# | `sammed_nucleocentric_norm.parquet` | Normalized SAMMed3D nucleocentric profiles |
# | `nucleocentric_morphem_norm.parquet` | Normalized morphem nucleocentric profiles |
#
# ## Notes
# - **MAD_robustize**: subtracts the median and divides by the MAD of the reference
#   population, producing a robust z-score that is less sensitive to outliers than
#   standard z-score normalization.
# - **Reference population**: DMSO-treated samples that passed all QC criteria
#   (the flags in `SC_QC_COLS`: missing values, small nucleus, large nucleus, high mass displacement, debris, no nucleus / low nucleus contrast, and two or more speckly channels).
#   Cells with a flag set to True are dropped before normalization.
# - Deep-learning single-cell and nucleocentric profiles use the same reference rule, on the
#   flags propagated by 7a: every flag in `SC_QC_COLS` must be explicitly False. Rows with no
#   handcrafted counterpart have NaN flags, so they stay in the output but not in the reference.
# - No QC decision uses the organoid masks: cells are not dropped for a flagged or missing parent
#   organoid, and organoids are not dropped for their size.
# - Organoid profiles are normalized to the whole plate, not to DMSO.

# In[1]:


import os
import pathlib

import numpy as np
import pandas as pd
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from image_analysis_3D.file_utils.qc_flags import (
    QC_FILTERS,
    check_qc_flags,
    check_qc_parts,
)
from pycytominer import normalize

root_dir, in_notebook = init_notebook()

profile_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot/NF1_organoid_data")).resolve(),
    root_dir,
)


# In[2]:


if not in_notebook:
    args = parse_args()
    patient = args["patient"]
    image_based_profiles_subparent_name = args["image_based_profiles_subparent_name"]

else:
    patient = "SARCO219_T2"
    image_based_profiles_subparent_name = "image_based_profiles"


# ## Functions

# In[3]:


ROW_NA_CUTOFF = 0.20  # drop rows with >20% NaN across feature columns
# the same flags count as failed in the 7b figures
SC_QC_COLS = list(QC_FILTERS)


def _drop_qc_samples(
    df: pd.DataFrame, qc_cols: list[str], verbose: bool = False
) -> pd.DataFrame:
    """
    If the sample has at least one true in the qc columns, then drop
    that sample

    Parameters
    ----------
    df : pd.DataFrame
        annotated sample df
    qc_cols : list[str]
        List of quality control columns to check

    Returns
    -------
    pd.DataFrame
        DataFrame with quality control samples dropped
    """
    check_qc_flags(df.columns, "The profile")
    # the debris and speckly part flags are removed through their umbrella flags
    check_qc_parts(df, "The profile")
    start_shape = df.shape
    df = df[~df[qc_cols].any(axis=1)]
    end_shape = df.shape
    if verbose:
        print(
            f"  Dropped {start_shape[0] - end_shape[0]} rows ({(start_shape[0] - end_shape[0]) / start_shape[0]:.1%}) with quality control issues"
        )

    return df


def _dmso_qc_samples_query(qc_cols: list[str]) -> str:
    """Build a pandas query string for DMSO rows where every QC flag is explicitly False."""
    qc_filter = " and ".join(f"`{col}` == False" for col in qc_cols)
    return f"Metadata_Experiment_Treatment == 'DMSO' and {qc_filter}"


ROW_NA_CUTOFF = 0.20  # drop rows with >20% NaN across feature columns


def infs_to_nans(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Replace infinite values with NaN in the specified feature columns."""
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def drop_high_na_rows(
    df: pd.DataFrame, feature_cols: list[str], cutoff: float = ROW_NA_CUTOFF
) -> pd.DataFrame:
    """Drop rows where the fraction of NaN feature values exceeds cutoff."""
    row_na_frac = df[feature_cols].isnull().mean(axis=1)
    mask = row_na_frac <= cutoff
    n_dropped = (~mask).sum()
    if n_dropped > 0:
        print(
            f"  Dropped {n_dropped} rows ({n_dropped / len(df):.1%}) with >{cutoff:.0%} NaN features"
        )
    else:
        print(f"  No rows dropped (all rows have <={cutoff:.0%} NaN features)")
    return df.loc[mask].reset_index(drop=True)


def call_both_na_filters(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Apply both metadata and feature NaN filters."""
    df = infs_to_nans(df, feature_cols)
    df = drop_high_na_rows(df, feature_cols)
    return df


# In[4]:


## Pathing
sc_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/4.qc_profiles/sc_flagged_outliers.parquet"
).resolve(strict=True)
organoid_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/3.annotated_profiles/organoid_anno.parquet"
).resolve(strict=True)
# The 4 deep-learning inputs are optional: a dataset with no deep-learning
# features (e.g. ZEDProfiler-only) never has these files, so each
# is only resolved here if it actually exists -- normalization for that
# profile type is skipped below rather than crashing on a missing input.
sc_sammed_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/4.qc_profiles/sammed_sc_flagged_outliers.parquet"
).resolve()
organoid_sc_sammed_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/3.annotated_profiles/sammed_organoid_anno.parquet"
).resolve()
nucleocentric_sammed_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/4.qc_profiles/nucleocentric_sammed_flagged_outliers.parquet"
).resolve()
nucleocentric_morphem_annotated_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/4.qc_profiles/nucleocentric_morphem_flagged_outliers.parquet"
).resolve()
has_sc_sammed = sc_sammed_annotated_path.exists()
has_organoid_sammed = organoid_sc_sammed_annotated_path.exists()
has_nucleocentric_sammed = nucleocentric_sammed_annotated_path.exists()
has_nucleocentric_morphem = nucleocentric_morphem_annotated_path.exists()


# output path
sc_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/sc_norm.parquet"
).resolve()
organoid_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/organoid_norm.parquet"
).resolve()
sc_sammed_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/sammed_sc_norm.parquet"
).resolve()
organoid_sc_sammed_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/sammed_organoid_norm.parquet"
).resolve()
nucleocentric_sammed_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/sammed_nucleocentric_norm.parquet"
).resolve()
nucleocentric_morphem_normalized_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/5.normalized_profiles/nucleocentric_morphem_norm.parquet"
).resolve()
sc_normalized_output_path.parent.mkdir(parents=True, exist_ok=True)


# In[5]:


sc_annotated_profiles = pd.read_parquet(sc_annotated_path)
sc_sammed_annotated_profiles = (
    pd.read_parquet(sc_sammed_annotated_path) if has_sc_sammed else None
)
organoid_annotated_profiles = pd.read_parquet(organoid_annotated_path)
organoid_sammed_annotated_profiles = (
    pd.read_parquet(organoid_sc_sammed_annotated_path) if has_organoid_sammed else None
)
nucleocentric_sammed_annotated_profiles = (
    pd.read_parquet(nucleocentric_sammed_annotated_path)
    if has_nucleocentric_sammed
    else None
)
nucleocentric_morphem_annotated_profiles = (
    pd.read_parquet(nucleocentric_morphem_annotated_path)
    if has_nucleocentric_morphem
    else None
)
if "well_fov" in sc_annotated_profiles.columns:
    sc_annotated_profiles.drop(columns=["well_fov"], inplace=True)


# In[6]:


# drop the cells that fail QC. Organoids have no QC flags, so no organoid is dropped here.
sc_annotated_profiles = _drop_qc_samples(
    df=sc_annotated_profiles, qc_cols=SC_QC_COLS, verbose=True
)
if has_sc_sammed:
    sc_sammed_annotated_profiles = _drop_qc_samples(
        df=sc_sammed_annotated_profiles, qc_cols=SC_QC_COLS, verbose=True
    )
if has_nucleocentric_sammed:
    nucleocentric_sammed_annotated_profiles = _drop_qc_samples(
        df=nucleocentric_sammed_annotated_profiles, qc_cols=SC_QC_COLS, verbose=True
    )
if has_nucleocentric_morphem:
    nucleocentric_morphem_annotated_profiles = _drop_qc_samples(
        df=nucleocentric_morphem_annotated_profiles, qc_cols=SC_QC_COLS, verbose=True
    )


# In[7]:


# Metadata columns start with "Metadata_". Use startswith for precision
# to avoid matching feature columns that happen to contain the word "Metadata".
sc_metadata_cols = [
    col for col in sc_annotated_profiles.columns if col.startswith("Metadata_")
]
sc_sammed_metadata_cols = (
    [col for col in sc_sammed_annotated_profiles.columns if "Metadata" in col]
    if has_sc_sammed
    else []
)
organoid_metadata_cols = [
    col for col in organoid_annotated_profiles.columns if "Metadata" in col
]
organoid_sc_sammed_metadata_cols = (
    [col for col in organoid_sammed_annotated_profiles.columns if "Metadata" in col]
    if has_organoid_sammed
    else []
)
nucleocentric_sammed_metadata_cols = (
    [
        col
        for col in nucleocentric_sammed_annotated_profiles.columns
        if "Metadata" in col
    ]
    if has_nucleocentric_sammed
    else []
)
nucleocentric_morphem_metadata_cols = (
    [
        col
        for col in nucleocentric_morphem_annotated_profiles.columns
        if "Metadata" in col
    ]
    if has_nucleocentric_morphem
    else []
)

# get the feature columns by excluding the metadata columns
sc_feature_cols = [
    col for col in sc_annotated_profiles.columns if col not in sc_metadata_cols
]
sc_sammed_feature_cols = (
    [
        col
        for col in sc_sammed_annotated_profiles.columns
        if col not in sc_sammed_metadata_cols
    ]
    if has_sc_sammed
    else []
)
organoid_feature_cols = [
    col
    for col in organoid_annotated_profiles.columns
    if col not in organoid_metadata_cols
]
organoid_sc_sammed_feature_cols = (
    [
        col
        for col in organoid_sammed_annotated_profiles.columns
        if col not in organoid_sc_sammed_metadata_cols
    ]
    if has_organoid_sammed
    else []
)
nucleocentric_sammed_feature_cols = (
    [
        col
        for col in nucleocentric_sammed_annotated_profiles.columns
        if col not in nucleocentric_sammed_metadata_cols
    ]
    if has_nucleocentric_sammed
    else []
)
nucleocentric_morphem_feature_cols = (
    [
        col
        for col in nucleocentric_morphem_annotated_profiles.columns
        if col not in nucleocentric_morphem_metadata_cols
    ]
    if has_nucleocentric_morphem
    else []
)


# ## Normalize the profiles
#
# For each profile type, metadata columns (those starting with `Metadata_`) are
# identified and separated from feature columns. Features are then normalized using
# `MAD_robustize` from pycytominer.
#
# For single-cell and nucleocentric profiles (hand-crafted and deep-learning), the reference population is DMSO-treated
# samples that passed all QC checks — i.e., all flags in `SC_QC_COLS` are `False`.
# This prevents outlier cells from skewing the normalization fit while keeping them
# in the output for downstream filtering decisions.
#
# Rows with NaN flags (deep-learning objects with no hand-crafted counterpart, see 7a) are not
# in the reference either, because NaN is not False. They stay in the output.
#
# Organoid profiles are normalized to the whole plate, because there are few DMSO organoids.

# In[8]:


print(f"Row-level NaN filter (cutoff: >{ROW_NA_CUTOFF:.0%} NaN per row)")
sc_annotated_profiles = call_both_na_filters(sc_annotated_profiles, sc_feature_cols)
print(f"  SC handcrafted: {len(sc_annotated_profiles)} rows remaining")
print("  --------------")
organoid_annotated_profiles = call_both_na_filters(
    organoid_annotated_profiles, organoid_feature_cols
)
print(f"  Organoid handcrafted: {len(organoid_annotated_profiles)} rows remaining")
print("  --------------")


# ## Run normalization

# In[9]:


sc_normalized_df = normalize(
    profiles=sc_annotated_profiles,
    features=sc_feature_cols,
    meta_features=sc_metadata_cols,
    method="standardize",
    samples=_dmso_qc_samples_query(SC_QC_COLS),
    output_file=sc_normalized_output_path,
    output_type="parquet",
)
if has_sc_sammed:
    sc_sammed_normalized_df = normalize(
        profiles=sc_sammed_annotated_profiles,
        features=sc_sammed_feature_cols,
        meta_features=sc_sammed_metadata_cols,
        method="standardize",
        samples=_dmso_qc_samples_query(SC_QC_COLS),
        output_file=sc_sammed_normalized_output_path,
        output_type="parquet",
    )
if has_nucleocentric_sammed:
    nucleocentric_sammed_normalized_df = normalize(
        profiles=nucleocentric_sammed_annotated_profiles,
        features=nucleocentric_sammed_feature_cols,
        meta_features=nucleocentric_sammed_metadata_cols,
        method="standardize",
        samples=_dmso_qc_samples_query(SC_QC_COLS),
        output_file=nucleocentric_sammed_normalized_output_path,
        output_type="parquet",
    )
if has_nucleocentric_morphem:
    nucleocentric_morphem_normalized_df = normalize(
        profiles=nucleocentric_morphem_annotated_profiles,
        features=nucleocentric_morphem_feature_cols,
        meta_features=nucleocentric_morphem_metadata_cols,
        method="standardize",
        samples=_dmso_qc_samples_query(SC_QC_COLS),
        output_file=nucleocentric_morphem_normalized_output_path,
        output_type="parquet",
    )

# for organoid normalization
# we will normalize to the whole plate instead of just the DMSO samples,
# since there are fewer organoid samples and thus
# fewer DMSO samples to use for normalization.


# type cast to all float64 so numpy and scipy can properly handle the data during normalization
organoid_annotated_profiles[organoid_feature_cols] = organoid_annotated_profiles[
    organoid_feature_cols
].astype("float64")
if has_organoid_sammed:
    organoid_sammed_annotated_profiles[organoid_sc_sammed_feature_cols] = (
        organoid_sammed_annotated_profiles[organoid_sc_sammed_feature_cols].astype(
            "float64"
        )
    )
organoid_normalized_df = normalize(
    profiles=organoid_annotated_profiles,
    features=organoid_feature_cols,
    meta_features=organoid_metadata_cols,
    method="standardize",
    output_file=organoid_normalized_output_path,
    output_type="parquet",
)
if has_organoid_sammed:
    organoid_sc_sammed_normalized_df = normalize(
        profiles=organoid_sammed_annotated_profiles,
        features=organoid_sc_sammed_feature_cols,
        meta_features=organoid_sc_sammed_metadata_cols,
        method="standardize",
        output_file=organoid_sc_sammed_normalized_output_path,
        output_type="parquet",
    )


output_df_paths = [sc_normalized_output_path, organoid_normalized_output_path]
if has_sc_sammed:
    output_df_paths.append(sc_sammed_normalized_output_path)
if has_organoid_sammed:
    output_df_paths.append(organoid_sc_sammed_normalized_output_path)
if has_nucleocentric_sammed:
    output_df_paths.append(nucleocentric_sammed_normalized_output_path)
if has_nucleocentric_morphem:
    output_df_paths.append(nucleocentric_morphem_normalized_output_path)
for output_path in output_df_paths:
    if not output_path.exists():
        print(f"Error: Normalized output file {output_path} was not created.")
