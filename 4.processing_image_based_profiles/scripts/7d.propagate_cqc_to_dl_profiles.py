#!/usr/bin/env python
# coding: utf-8

# # 7d. Propagate CQC Flags to Deep-Learning Profiles
#
# ## Purpose
# Propagate cosmicqc (`Metadata_cqc_*`) flags from handcrafted profiles onto the
# corresponding deep-learning profiles, which have no native QC step.
#
# This is **step 7d of Stage 4 (image-based profiling)**. It runs once per patient
# and must follow `7b.single_cell_qc.ipynb` (which produces the CQC-flagged
# handcrafted profiles used as the source here) and `7c.desbris_filter.ipynb`.
# 7c is exploration only and does not change `sc_flagged_outliers.parquet`, so the
# debris flags are not propagated yet.
#
# ## Inputs
#
# | File | Role |
# |---|---|
# | `4.qc_profiles/sc_flagged_outliers.parquet` | Source of CQC flags for SC cells |
# | `4.qc_profiles/organoid_flagged_outliers.parquet` | Source of CQC flags for organoids |
# | `3.annotated_profiles/sammed_sc_anno.parquet` | DL SC profile to annotate |
# | `3.annotated_profiles/sammed_organoid_anno.parquet` | DL organoid profile to annotate |
# | `3.annotated_profiles/nucleocentric_sammed_anno.parquet` | DL nucleocentric (SAMMed3D) |
# | `3.annotated_profiles/nucleocentric_morphem_anno.parquet` | DL nucleocentric (morphem) |
#
# ## Outputs
#
# Four CQC-annotated parquets in `4.qc_profiles/`:
#
# | File | Notes |
# |---|---|
# | `sammed_sc_flagged_outliers.parquet` | SC CQC flags propagated |
# | `sammed_organoid_flagged_outliers.parquet` | organoid CQC flags propagated |
# | `nucleocentric_sammed_flagged_outliers.parquet` | SC CQC flags propagated |
# | `nucleocentric_morphem_flagged_outliers.parquet` | SC CQC flags propagated |
#
# Rows with no handcrafted counterpart keep NaN CQC flags (NaN is **not** "passed QC").
# The step fails if more than 10% of a profile's rows are unmatched.
#
# ## Join key
# `(Metadata_Experiment_WellFOV, Metadata_Object_ObjectID)` uniquely identifies
# each object within a patient. This key is present in all profiles, but it is not
# written the same way in all of them, so it is normalized before the join
# (the profiles' own columns are not changed):
#
# - **Well-FOV**: handcrafted profiles write `C11_4`, deep-learning profiles write `C11-4`.
# - **Object ID dtype**: Int64, int64 or float64 depending on the file.
# - **Rescaled labels**: in some FOVs the deep-learning object IDs are the real label
#   times 257 (257, 514, 771, ...), because the masks were read as uint8 and rescaled to
#   uint16. Where every ID in a FOV is a multiple of 257, the IDs are divided by 257.
#   This is a workaround: the real fix is in the deep-learning feature extraction.
#
# After these fixes, about 0-2% of deep-learning rows per patient have no handcrafted
# row: the two feature pipelines keep slightly different objects.
#
# ## Notes on unmatched rows
# After the key fixes above, 0-2.4% of the deep-learning rows per patient (up to 5% for
# `sammed_organoid` in NF0014_T1) have no row in the handcrafted profile: the deep-learning
# and handcrafted pipelines kept slightly different objects. No CQC flags can be propagated
# to them, so they keep all CQC columns as NaN. Downstream users should be aware that
# NaN CQC ≠ "passed QC" for these objects.
#
# Resolving this mismatch requires upstream investigation:
# - Identify why each pipeline keeps objects the other drops
# - Determine whether equivalent QC criteria can be applied to SAM-Med outputs
#   directly (e.g., organoid volume/shape thresholds from the DL embeddings)

# In[1]:


import os
import pathlib

import pandas as pd
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)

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
    patient = "NF0014_T2"
    image_based_profiles_subparent_name = "image_based_profiles"

# ## Functions

# In[3]:


# uint8 label images rescaled to uint16 (e.g. skimage img_as_uint) turn label k into k * 257
UINT8_TO_UINT16_SCALE = 257


def normalized_join_key(
    df: pd.DataFrame, undo_label_rescale: bool = False, verbose: bool = True
) -> pd.DataFrame:
    """Join key in one format for every profile.

    - The handcrafted profiles store the well-FOV as ``C11_4`` and the deep-learning
      profiles as ``C11-4``.
    - The object ID dtype differs between files (Int64, int64, float64).
    - ``undo_label_rescale``: in some FOVs the deep-learning profiles carry object IDs
      that are the real label times 257 (257, 514, 771, ...): the masks were read as
      uint8 and rescaled to uint16. In a FOV where *every* ID is a multiple of 257,
      the IDs are divided by 257. Use it on the deep-learning profiles only.

    The profiles' own key columns are not changed.
    """
    well_fov = (
        df["Metadata_Experiment_WellFOV"]
        .astype("string")
        .str.replace("-", "_", regex=False)
    )
    object_id = pd.to_numeric(df["Metadata_Object_ObjectID"]).astype("Int64")
    if undo_label_rescale:
        rescaled_fov = (
            (object_id % UINT8_TO_UINT16_SCALE == 0)
            .groupby(well_fov, dropna=False)
            .transform(lambda s: bool(s.dropna().all()) and s.notna().any())
            .fillna(False)
            .astype(bool)
        )
        if verbose and rescaled_fov.any():
            print(
                f"  undoing the x{UINT8_TO_UINT16_SCALE} label rescale in "
                f"{well_fov[rescaled_fov].nunique()} FOVs ({int(rescaled_fov.sum())} rows)"
            )
        object_id = object_id.where(~rescaled_fov, object_id // UINT8_TO_UINT16_SCALE)
    return pd.DataFrame(
        {
            "Metadata_Experiment_WellFOV": well_fov,
            "Metadata_Object_ObjectID": object_id,
        },
        index=df.index,
    )


def assert_unique_key(df, name, cols=None, undo_label_rescale=False):
    """Raise if JOIN_KEY is not unique in df, reporting the offending keys and
    which columns differ between the duplicated rows. Rows with a null in any
    JOIN_KEY column can't join to anything, so they're excluded from the check."""
    df = df if cols is None else df[cols]
    df = df.assign(
        **normalized_join_key(df, undo_label_rescale=undo_label_rescale, verbose=False)
    )
    df = df.dropna(subset=JOIN_KEY)
    dup_mask = df.duplicated(subset=JOIN_KEY, keep=False)
    if not dup_mask.any():
        return
    dups = df[dup_mask].sort_values(JOIN_KEY)
    differing = [
        c
        for c in dups.columns
        if c not in JOIN_KEY
        and dups.groupby(JOIN_KEY, dropna=False)[c].nunique(dropna=False).gt(1).any()
    ]
    raise AssertionError(
        f"{name}: join key is not unique — {df.duplicated(subset=JOIN_KEY).sum()} "
        f"extra rows across {dups.groupby(JOIN_KEY, dropna=False).ngroups} keys. "
        f"Columns differing between duplicates: {differing or 'none (exact duplicates)'}.\n"
        f"{dups[JOIN_KEY + differing[:5]].head(10).to_string()}"
    )


def propagate_cqc(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    cqc_cols: list[str],
    source_name: str,
    target_name: str,
    max_unmatched_fraction: float = 0.10,
) -> pd.DataFrame:
    """Join CQC flag columns from source onto target using the composite join key.

    Parameters
    ----------
    source_df : pd.DataFrame
        Handcrafted profile with Metadata_cqc_* columns.
    target_df : pd.DataFrame
        DL profile to annotate.
    cqc_cols : list[str]
        CQC column names to propagate.
    source_name : str
        Human-readable name for error messages.
    target_name : str
        Human-readable name for error messages.
    max_unmatched_fraction : float
        Fail when more than this share of target rows has no source row.
        A few unmatched rows are expected: the deep-learning and handcrafted
        profiles keep slightly different objects. A large share means the join
        key is broken (as it was before the well-FOV and label fixes).
        Unmatched rows are kept with NaN CQC flags (NaN is not "passed QC").
    """
    # Null-key source rows can't be joined (pandas would otherwise match NaN to NaN)
    source_key_df = source_df[JOIN_KEY + cqc_cols].assign(
        **normalized_join_key(source_df)
    )
    source_key_df = source_key_df.dropna(subset=JOIN_KEY).rename(
        columns={col: f"_join_{col}" for col in JOIN_KEY}
    )
    join_cols = [f"_join_{col}" for col in JOIN_KEY]

    # Assert join key is unique (1:1) among non-null keys in both source and target;
    # null-key target rows are kept and end up unmatched (NaN CQC flags)
    assert_unique_key(source_df, source_name, cols=JOIN_KEY + cqc_cols)
    assert_unique_key(target_df, target_name, undo_label_rescale=True)

    target_keys = normalized_join_key(target_df, undo_label_rescale=True).rename(
        columns={col: f"_join_{col}" for col in JOIN_KEY}
    )
    merged = (
        pd.concat([target_df, target_keys], axis=1)
        .merge(source_key_df, on=join_cols, how="left", validate="m:1")
        .drop(columns=join_cols)
    )

    # Check for rows in target with no matching source row
    unmatched = merged[cqc_cols[0]].isna().sum() if cqc_cols else 0
    n_target = len(target_df)

    unmatched_fraction = unmatched / n_target if n_target else 0.0
    assert unmatched_fraction <= max_unmatched_fraction, (
        f"{target_name}: {unmatched}/{n_target} rows ({unmatched_fraction:.1%}) have no matching "
        f"{source_name} row, above the {max_unmatched_fraction:.0%} limit. The join key is probably "
        f"broken: compare Metadata_Experiment_WellFOV and Metadata_Object_ObjectID in both files."
    )
    print(
        f"{target_name}: {n_target - unmatched}/{n_target} rows matched to {source_name}; "
        f"{unmatched} ({unmatched_fraction:.1%}) have no handcrafted counterpart and keep NaN CQC flags."
    )

    assert len(merged) == len(target_df), (
        f"Row count changed after merge: {len(target_df)} → {len(merged)}. "
        f"This indicates a join key issue (e.g. many:1 match). "
        f"Check for duplicates in {source_name}."
    )

    return merged


# ## Paths

# In[4]:


base = (
    pathlib.Path(profile_base_dir)
    / "data"
    / patient
    / image_based_profiles_subparent_name
)
qc_dir = base / "4.qc_profiles"
anno_dir = base / "3.annotated_profiles"
qc_dir.mkdir(parents=True, exist_ok=True)

# Source CQC profiles (handcrafted, already flagged)
sc_cqc_path = (qc_dir / "sc_flagged_outliers.parquet").resolve(strict=True)
organoid_cqc_path = (qc_dir / "organoid_flagged_outliers.parquet").resolve(strict=True)

# DL profiles to annotate. This entire step exists only to propagate flags onto
# deep-learning profiles, so a dataset with no deep-learning features at all
# (e.g. ZEDProfiler-only, where 6.annotation.py never writes any of these 4
# files for any patient) has nothing for this step to do -- skip it cleanly
# rather than crashing on a missing input.
_dl_anno_paths = {
    "sammed_sc": anno_dir / "sammed_sc_anno.parquet",
    "sammed_organoid": anno_dir / "sammed_organoid_anno.parquet",
    "nucleocentric_sammed": anno_dir / "nucleocentric_sammed_anno.parquet",
    "nucleocentric_morphem": anno_dir / "nucleocentric_morphem_anno.parquet",
}
_missing_dl_anno = sorted(name for name, p in _dl_anno_paths.items() if not p.exists())
if len(_missing_dl_anno) == len(_dl_anno_paths):
    print(
        f"No deep-learning annotated profiles found under {anno_dir} -- skipping "
        "7d entirely (this dataset has no deep-learning features to propagate "
        "CQC flags onto)."
    )
    raise SystemExit(0)
if _missing_dl_anno:
    # Partial presence is reachable: 6.annotation.py writes each of the four
    # outputs under its own independent has_* flag (e.g. a dataset with
    # SAMMed3D SC/organoid features but no nucleocentric data produces only
    # 2 of the 4 files). This script's downstream logic assumes all four are
    # present, so fail loudly with the specific missing files rather than
    # letting resolve(strict=True) below raise an unhelpful bare
    # FileNotFoundError for whichever one happens first.
    raise FileNotFoundError(
        f"Partial deep-learning annotated profiles under {anno_dir}: "
        f"missing {_missing_dl_anno}. 7d requires all four to be present "
        "(or none)."
    )

sammed_sc_path = _dl_anno_paths["sammed_sc"].resolve(strict=True)
sammed_organoid_path = _dl_anno_paths["sammed_organoid"].resolve(strict=True)
nucleocentric_sammed_path = _dl_anno_paths["nucleocentric_sammed"].resolve(strict=True)
nucleocentric_morphem_path = _dl_anno_paths["nucleocentric_morphem"].resolve(
    strict=True
)

# Outputs
sammed_sc_output_path = (qc_dir / "sammed_sc_flagged_outliers.parquet").resolve()
sammed_organoid_output_path = (
    qc_dir / "sammed_organoid_flagged_outliers.parquet"
).resolve()
nucleocentric_sammed_output_path = (
    qc_dir / "nucleocentric_sammed_flagged_outliers.parquet"
).resolve()
nucleocentric_morphem_output_path = (
    qc_dir / "nucleocentric_morphem_flagged_outliers.parquet"
).resolve()

# ## Load profiles

# In[5]:


sc_cqc_df = pd.read_parquet(sc_cqc_path)
organoid_cqc_df = pd.read_parquet(organoid_cqc_path)

sammed_sc_df = pd.read_parquet(sammed_sc_path)
sammed_organoid_df = pd.read_parquet(sammed_organoid_path)
nucleocentric_sammed_df = pd.read_parquet(nucleocentric_sammed_path)
nucleocentric_morphem_df = pd.read_parquet(nucleocentric_morphem_path)

print(f"SC CQC source:          {sc_cqc_df.shape}")
print(f"Organoid CQC source:    {organoid_cqc_df.shape}")
print(f"SAMMed SC:              {sammed_sc_df.shape}")
print(f"SAMMed organoid:        {sammed_organoid_df.shape}")
print(f"Nucleocentric SAMMed:   {nucleocentric_sammed_df.shape}")
print(f"Nucleocentric morphem:  {nucleocentric_morphem_df.shape}")

# ## Extract CQC columns and validate join key

# In[6]:


JOIN_KEY = ["Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID"]
CQC_PREFIX = "Metadata_cqc_"

sc_cqc_cols = [c for c in sc_cqc_df.columns if c.startswith(CQC_PREFIX)]
organoid_cqc_cols = [c for c in organoid_cqc_df.columns if c.startswith(CQC_PREFIX)]

print(f"SC CQC columns to propagate: {sc_cqc_cols}")
print(f"Organoid CQC columns to propagate: {organoid_cqc_cols}")

# Validate join key is present in all profiles
for name, df in [
    ("sc_cqc", sc_cqc_df),
    ("organoid_cqc", organoid_cqc_df),
    ("sammed_sc", sammed_sc_df),
    ("sammed_organoid", sammed_organoid_df),
    ("nucleocentric_sammed", nucleocentric_sammed_df),
    ("nucleocentric_morphem", nucleocentric_morphem_df),
]:
    for col in JOIN_KEY:
        assert col in df.columns, (
            f"Join key column '{col}' missing from {name}. "
            f"Cannot propagate CQC flags without a reliable join key."
        )

print("\nJoin key present in all profiles. ✓")

# ## Propagate SC CQC flags to DL SC profiles

# In[7]:


sammed_sc_flagged = propagate_cqc(
    source_df=sc_cqc_df,
    target_df=sammed_sc_df,
    cqc_cols=sc_cqc_cols,
    source_name="sc_cqc",
    target_name="sammed_sc",
)

nucleocentric_sammed_flagged = propagate_cqc(
    source_df=sc_cqc_df,
    target_df=nucleocentric_sammed_df,
    cqc_cols=sc_cqc_cols,
    source_name="sc_cqc",
    target_name="nucleocentric_sammed",
)

nucleocentric_morphem_flagged = propagate_cqc(
    source_df=sc_cqc_df,
    target_df=nucleocentric_morphem_df,
    cqc_cols=sc_cqc_cols,
    source_name="sc_cqc",
    target_name="nucleocentric_morphem",
)

# ## Propagate organoid CQC flags to sammed_organoid
#
# A few sammed_organoid rows (0-4% per patient) have no matching handcrafted organoid:
# these organoids are not in the handcrafted organoid profile but are kept in the SAM-Med
# embeddings. They keep NaN CQC flags in the output.

# In[8]:


sammed_organoid_flagged = propagate_cqc(
    source_df=organoid_cqc_df,
    target_df=sammed_organoid_df,
    cqc_cols=organoid_cqc_cols,
    source_name="organoid_cqc",
    target_name="sammed_organoid",
)

# Report the unmatched organoids so they can be investigated upstream
unmatched_mask = sammed_organoid_flagged[organoid_cqc_cols[0]].isna()
if unmatched_mask.any():
    print("\nUnmatched sammed_organoid rows (no handcrafted counterpart):")
    print(
        sammed_organoid_flagged.loc[
            unmatched_mask, ["Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID"]
        ].to_string(index=False)
    )

# ## Write outputs

# In[9]:


sammed_sc_flagged.to_parquet(sammed_sc_output_path, index=False)
sammed_organoid_flagged.to_parquet(sammed_organoid_output_path, index=False)
nucleocentric_sammed_flagged.to_parquet(nucleocentric_sammed_output_path, index=False)
nucleocentric_morphem_flagged.to_parquet(nucleocentric_morphem_output_path, index=False)

print("Outputs written:")
print(f"  {sammed_sc_output_path}")
print(f"  {sammed_organoid_output_path}")
print(f"  {nucleocentric_sammed_output_path}")
print(f"  {nucleocentric_morphem_output_path}")
