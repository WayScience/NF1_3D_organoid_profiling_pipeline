#!/usr/bin/env python
# coding: utf-8

# # 7a. Single-cell QC
#
# ## Purpose
# Flag low-quality single cells of one patient, in four parts:
#
# 1. **Nucleus QC**: flag cells with missing values, abnormally small or large nuclei, or high mass displacement.
# 2. **Debris, nucleus contrast and speckle filters**: flag segmented "cells" that lack a nucleus, or that appear to lack one,
#    nuclei that do not stand out from the DNA signal around them, and cells with two or more channels that are only noise.
# 3. **Save**: write the flags to the single-cell profile and copy them to the deep-learning profiles, which have no QC of their own.
# 4. **Check the cutoffs of part 2**: figures only.
#
# This notebook only sets flags. Step 8 removes a cell when **any** of these flags is True:
#
# | Part | Flag |
# |---|---|
# | 1 | `Metadata_cqc_nan_detected` |
# | 1 | `Metadata_cqc_small_nuclei_outlier` |
# | 1 | `Metadata_cqc_large_nuclei_outlier` |
# | 1 | `Metadata_cqc_mass_displacement_outlier` |
# | 2 | `Metadata_cqc_debris` (any of the four `Metadata_cqc_debris_<condition>_is_outlier` flags) |
# | 2 | `Metadata_cqc_no_or_low_contrast_nucleus` |
# | 2 | `Metadata_cqc_speckly_channels` (two or more of the four `Metadata_cqc_speckly_<channel>` flags) |
#
# 7b and step 8 read this list from `image_analysis_3D/file_utils/qc_flags.py`.
#
# **No QC decision uses the organoid masks.** A cell is not flagged because of the size of its parent
# organoid, or because it has no parent organoid (`Metadata_Object_ParentOrganoid == -1`). There is no
# organoid QC step.
#
# This is **step 7a of Stage 4 (image-based profiling)**. It runs once per patient and must follow `6.annotation.ipynb`.
# The figures of part 4 are last because they are slow and no later step needs them.
#
# ## Inputs
# All in `data/{patient}/`:
# - `image_based_profiles/3.annotated_profiles/sc_anno.parquet`
# - `image_based_profiles/3.annotated_profiles/{sammed_sc,nucleocentric_sammed,nucleocentric_morphem}_anno.parquet` (each one is optional)
# - `segmentation_masks/{well_fov}/{cell,nuclei}_mask.tiff`
# - `zstack_images/{well_fov}/{well_fov}_{405,555}.tif` (DNA, AGP)
# - `4.processing_image_based_profiles/data/qc_thresholds/single_cell_outlier_thresholds.json` (in the repository): nucleus thresholds per patient
#
# ## Outputs
# In `data/{patient}/image_based_profiles/4.qc_profiles/`:
#
# | File | Part | Content |
# |---|---|---|
# | `sc_flagged_outliers.parquet` | 3 | single-cell profiles with the `Metadata_cqc_*` flags |
# | `{sammed_sc,nucleocentric_sammed,nucleocentric_morphem}_flagged_outliers.parquet` | 3 | deep-learning profiles with the same flags |
# | `sc_debris_mask_features.parquet` | 2 | cache of the metrics measured from the masks and the DNA image. A FOV is measured again when its mask or DNA files, object IDs or bounding boxes change |
# | `sc_speckle_scores.parquet` | 2 | cache of the speckle score of each channel. A FOV is measured again when its cell mask or channel files, object IDs or bounding boxes change |
# | `4.processing_image_based_profiles/data/crop_cache/{patient}/*.npz` | 4 | cache of the 2D crops. Delete the folder, or set `REBUILD_CROP_CACHE = True`, after the images or masks change |
# | `sc_debris_flagged_exploration.parquet` | 4 | only when `SAVE_DEBRIS_PROFILES = True` |
#
# The debris figures go to `4.processing_image_based_profiles/figures/debris_filter/{patient}/`.

# In[1]:


import hashlib
import json
import os
import pathlib
import tempfile

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import pyvista as pv
import umap
from cosmicqc import find_outliers, label_outliers
from cytodataframe import CytoDataFrame
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from image_analysis_3D.file_utils.qc_flags import (
    MIN_SPECKLY_CHANNELS,
    QC_FILTERS,
    check_qc_flags,
    check_qc_parts,
)
from image_analysis_3D.image_utils.speckle import speckle_score
from image_analysis_3D.visualization_utils import crop_utils
from image_analysis_3D.visualization_utils.crop_utils import (
    CHANNEL_CODES,
    object_bbox,
    open_volume,
)
from image_analysis_3D.visualization_utils.cytodataframe_utils import (
    CdfDataClass,
    add_label_overlay_and_scale_bar,
    make_voxel_view,
)
from scipy.ndimage import distance_transform_edt
from sklearn.preprocessing import StandardScaler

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

# Write the single-cell profiles with the debris metrics and flags to a separate file
SAVE_DEBRIS_PROFILES = False
# Crop montages are 3 rows x 4 columns
N_CROPS = 12
CROP_COLUMNS = 4
# Interactive 3D views (notebook only). They need port 8687 forwarded to the same local port.
SHOW_NUCLEI_3D_VIEWS = True
SHOW_DEBRIS_3D_VIEWS = False
N_NUCLEI_TO_VIEW = 10
RANDOM_STATE = 0
# Re-read every crop from the TIFFs and overwrite the crop cache
REBUILD_CROP_CACHE = False

# Nucleus contrast filter: a nucleus must be at least this many background standard
# deviations brighter (DNA) than the background ring around it. Same value for every patient.
MIN_NUCLEUS_CONTRAST = 1.0
# The ring starts this far from the nucleus outline (skips blur at the edge) and is this wide, in um
RING_GAP_UM = 0.5
RING_WIDTH_UM = 2.0
# With fewer background voxels than this (nucleus packed in by others), contrast is not measured
MIN_RING_VOXELS = 50

# Speckle filter: a channel with a lower score is noise in that cell (0 = noise, 1 = structure),
# and a cell with at least this many of those channels is flagged. Same values for every patient.
SPECKLE_CHANNELS = ["DNA", "ER", "AGP", "Mito"]
MIN_SPECKLE_SCORE = 0.2
# MIN_SPECKLY_CHANNELS (2) is in qc_flags.py, so step 8 checks the same rule
# distance in pixels between the compared pixels
SPECKLE_LAG = 2

OBJECT_KEYS = ["Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID"]
CQC_PREFIX = "Metadata_cqc_"


# ## Paths

# In[3]:


patient_dir = profile_base_dir / "data" / patient
anno_dir = patient_dir / image_based_profiles_subparent_name / "3.annotated_profiles"
qc_dir = patient_dir / image_based_profiles_subparent_name / "4.qc_profiles"
qc_dir.mkdir(parents=True, exist_ok=True)

sc_anno_path = (anno_dir / "sc_anno.parquet").resolve(strict=True)
sc_qc_path = qc_dir / "sc_flagged_outliers.parquet"

# a dataset without deep-learning features does not have these files
DL_PROFILES = ["sammed_sc", "nucleocentric_sammed", "nucleocentric_morphem"]

mask_feature_cache_path = qc_dir / "sc_debris_mask_features.parquet"
speckle_cache_path = qc_dir / "sc_speckle_scores.parquet"
debris_output_path = qc_dir / "sc_debris_flagged_exploration.parquet"
# in the repository (ignored by git), not on the mount: shared with 7b
crop_cache_dir = (
    root_dir / "4.processing_image_based_profiles" / "data" / "crop_cache" / patient
)
crop_cache_dir.mkdir(parents=True, exist_ok=True)
figure_dir = (
    root_dir
    / "4.processing_image_based_profiles"
    / "figures"
    / "debris_filter"
    / patient
)
figure_dir.mkdir(parents=True, exist_ok=True)


# ## Functions
# ### 3D views
# - There are no `Image_FileName_*` columns, so each row's raw image path is built from
#   the patient and well-FOV metadata.
# - Every well-FOV's mask file has the same generic name (for example `nuclei_mask.tiff`), but
#   `data_mask_context_dir` only matches masks by filename pattern within one directory.
#   `stage_mask` fills a scratch directory with per-well-FOV symlinks to the real masks,
#   renamed to embed each well-FOV's identifier, so matching works.
# - `backend="server"` renders server-side and streams images (the hybrid `"trame"`
#   backend's client-side geometry sync drops arrays when a table has many views), so
#   the in-view "Mask" checkbox toggles the overlay on/off; a red dot marks each object's center and a scale bar gives size in um.
#   Views stay blank unless port 8687 is forwarded to the same local port.

# In[4]:


# Serve the interactive trame views on a fixed port so VS Code Remote-SSH can
# forward it to the same local port (see .vscode/settings.json). This must be
# set before the first view renders; restart the kernel if it was already started.
pv.global_theme.trame.jupyter_server_port = 8687

# CytoDataFrame's `scale_bar` display option only draws on 2D crops, so wrap the hook
# that adds the mask overlay to each 3D plotter (interactive view and static snapshot)
# to also draw a scale bar. Keep the original on the class so re-running this cell
# does not stack wrappers.
if not hasattr(CytoDataFrame, "_orig_add_label_overlay_to_plotter"):
    CytoDataFrame._orig_add_label_overlay_to_plotter = (
        CytoDataFrame._add_label_overlay_to_plotter
    )
CytoDataFrame._add_label_overlay_to_plotter = add_label_overlay_and_scale_bar


def show_3d_views(df: pd.DataFrame, columns: list[str], compartment: str):
    """Interactive 3D views of the rows: DNA channel with the Nuclei or Cell mask overlaid."""
    # scratch directory (not part of the repo) holding per-well-FOV mask symlinks
    mask_link_dir = (
        pathlib.Path(tempfile.gettempdir())
        / "cytodataframe_nf1_3d_mask_links"
        / patient
        / compartment
    )
    mask_link_dir.mkdir(parents=True, exist_ok=True)
    cdf_params = CdfDataClass(
        profile_base_dir=profile_base_dir,
        patient=patient,
        well_fov=None,
        channel_code=CHANNEL_CODES["DNA"],
        channel="DNA",
        mask_link_dir=mask_link_dir,
        scale_bar_lengths_um=(1, 2, 5, 10, 20, 50, 100),
        mask_name=f"{compartment.lower()}_mask.tiff",
        # the TIFFs carry no voxel size, so it comes from the profiles (set in step 6)
        resolution_columns=[
            f"Metadata_Microscopy_{axis}ResolutionUm" for axis in "XYZ"
        ],
        bbox_column_map={
            f"{axis.lower()}_{bound.lower()}": f"Metadata_Location_{compartment}_{bound}{axis}"
            for axis in "XYZ"
            for bound in ("Min", "Max")
        },
        center_columns=[
            f"Metadata_Location_{compartment}_Center{axis}" for axis in "XYZ"
        ],
    )
    display(
        make_voxel_view(
            df, OBJECT_KEYS + columns + ["Image_FileName_DNA"], cdf_params
        ).show_widget_table(column="Image_FileName_DNA", backend="server")
    )


def show_nuclei(df: pd.DataFrame, columns: list[str]):
    """3D views of a random sample of nuclei. Each view is a live render, so only a few are shown."""
    if not (in_notebook and SHOW_NUCLEI_3D_VIEWS):
        return
    if df.empty:
        print("No nuclei to show")
        return
    sample = df.sample(n=min(N_NUCLEI_TO_VIEW, len(df)), random_state=RANDOM_STATE)
    show_3d_views(sample, columns, compartment="Nuclei")


# ### Join the flags to the deep-learning profiles

# In[5]:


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
    """Raise if OBJECT_KEYS is not unique in df, reporting the offending keys and
    which columns differ between the duplicated rows. Rows with a null in any
    OBJECT_KEYS column can't join to anything, so they're excluded from the check."""
    df = df if cols is None else df[cols]
    df = df.assign(
        **normalized_join_key(df, undo_label_rescale=undo_label_rescale, verbose=False)
    )
    df = df.dropna(subset=OBJECT_KEYS)
    dup_mask = df.duplicated(subset=OBJECT_KEYS, keep=False)
    if not dup_mask.any():
        return
    dups = df[dup_mask].sort_values(OBJECT_KEYS)
    differing = [
        c
        for c in dups.columns
        if c not in OBJECT_KEYS
        and dups.groupby(OBJECT_KEYS, dropna=False)[c].nunique(dropna=False).gt(1).any()
    ]
    raise AssertionError(
        f"{name}: join key is not unique — {df.duplicated(subset=OBJECT_KEYS).sum()} "
        f"extra rows across {dups.groupby(OBJECT_KEYS, dropna=False).ngroups} keys. "
        f"Columns differing between duplicates: {differing or 'none (exact duplicates)'}.\n"
        f"{dups[OBJECT_KEYS + differing[:5]].head(10).to_string()}"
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
    source_key_df = source_df[OBJECT_KEYS + cqc_cols].assign(
        **normalized_join_key(source_df)
    )
    source_key_df = source_key_df.dropna(subset=OBJECT_KEYS).rename(
        columns={col: f"_join_{col}" for col in OBJECT_KEYS}
    )
    join_cols = [f"_join_{col}" for col in OBJECT_KEYS]

    # Assert join key is unique (1:1) among non-null keys in both source and target;
    # null-key target rows are kept and end up unmatched (NaN CQC flags)
    assert_unique_key(source_df, source_name, cols=OBJECT_KEYS + cqc_cols)
    assert_unique_key(target_df, target_name, undo_label_rescale=True)

    target_keys = normalized_join_key(target_df, undo_label_rescale=True).rename(
        columns={col: f"_join_{col}" for col in OBJECT_KEYS}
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


# ### Image and mask access, and mask-based metrics
# The images and masks are uncompressed TIFFs, so they are memory-mapped and only the crop
# around each object is read from disk. `crop_utils` is shared with 7b.
# The debris helpers use the tables and cutoffs that part 2 defines.

# In[6]:


BBOX_COLUMNS = [
    f"Metadata_Location_{compartment}_{bound}{axis}"
    for compartment in ("Cell", "Nuclei")
    for bound in ("Min", "Max")
    for axis in "XYZ"
]


def volume_path(well_fov: str, kind: str) -> str:
    return crop_utils.volume_path(patient_dir, well_fov, kind)


def mask_signature(fov_df: pd.DataFrame) -> str:
    """Identifies the inputs of one FOV's metrics: mask and DNA files, object IDs, bounding boxes, ring."""
    well_fov = fov_df["Metadata_Experiment_WellFOV"].iloc[0]
    digest = hashlib.sha256(well_fov.encode())
    digest.update(f"ring:{RING_GAP_UM}:{RING_WIDTH_UM}:{MIN_RING_VOXELS};".encode())
    for kind in ("cell", "nuclei", "DNA"):
        stat = os.stat(volume_path(well_fov, kind))
        digest.update(f"{kind}:{stat.st_size}:{stat.st_mtime_ns};".encode())
    inputs = fov_df[["Metadata_Object_ObjectID"] + BBOX_COLUMNS].astype("float64")
    inputs = inputs.sort_values("Metadata_Object_ObjectID")
    digest.update(inputs.to_numpy().tobytes())
    return digest.hexdigest()


def nucleus_contrast(
    nuc_labels: np.ndarray, dna: np.ndarray, oid: int, pixel_um: float
) -> float:
    """DNA contrast-to-noise of one nucleus: (nucleus mean - ring mean) / ring standard deviation.

    The ring is drawn around the nucleus in each z-slice that holds it, and leaves out
    every other nucleus. Dividing by the ring's standard deviation makes the value
    independent of the camera offset and gain, so one cutoff works for every patient.

    Returns 0 when the nucleus has no voxels, and NaN when the ring is too small to measure.
    """
    nuc = nuc_labels == oid
    in_slice = nuc.any(axis=(1, 2))
    if not in_slice.any():
        return 0.0
    nuc, nuc_labels, dna = nuc[in_slice], nuc_labels[in_slice], dna[in_slice]
    distance_um = np.stack([distance_transform_edt(~s) for s in nuc]) * pixel_um
    ring = (
        (distance_um > RING_GAP_UM)
        & (distance_um <= RING_GAP_UM + RING_WIDTH_UM)
        & (nuc_labels == 0)
        & (dna > 0)  # the image borders are padded with zeros
    )
    if ring.sum() < MIN_RING_VOXELS:
        return np.nan
    background = dna[ring].astype(np.float64)
    difference = dna[nuc].mean(dtype=np.float64) - background.mean()
    return float(difference / max(background.std(), 1e-6))


def mask_features_for_fov(fov_df: pd.DataFrame) -> pd.DataFrame:
    well_fov = fov_df["Metadata_Experiment_WellFOV"].iloc[0]
    cell_mask = open_volume(volume_path(well_fov, "cell"))
    nuc_mask = open_volume(volume_path(well_fov, "nuclei"))
    dna_vol = open_volume(volume_path(well_fov, "DNA"))
    pixel_um = float(fov_df["Metadata_Microscopy_XResolutionUm"].iloc[0])
    ring_pad = int(np.ceil((RING_GAP_UM + RING_WIDTH_UM) / pixel_um)) + 1
    records = []
    for _, row in fov_df.iterrows():
        oid = row["Metadata_Object_ObjectID"]
        # padded so that the background ring fits; the cell and nucleus are the same at any padding
        bbox = object_bbox(row, pad_xy=ring_pad, shape=cell_mask.shape)
        cell = np.asarray(cell_mask[bbox]) == oid
        nuc_labels = np.asarray(nuc_mask[bbox])
        nuc = nuc_labels == oid
        cell_voxels, nuc_voxels = cell.sum(), nuc.sum()
        overlap = (cell & nuc).sum()
        other = (cell & (nuc_labels > 0) & ~nuc).sum()
        records.append(
            {
                "Metadata_Experiment_WellFOV": well_fov,
                "Metadata_Object_ObjectID": oid,
                "nucleus_voxels": int(nuc_voxels),
                "nucleus_contrast": nucleus_contrast(
                    nuc_labels, np.asarray(dna_vol[bbox]), oid, pixel_um
                ),
                "nucleus_in_cell_fraction": overlap / nuc_voxels if nuc_voxels else 0.0,
                "nucleus_occupancy_mask": overlap / cell_voxels
                if cell_voxels
                else np.nan,
                "other_nuclei_occupancy": other / cell_voxels
                if cell_voxels
                else np.nan,
            }
        )
    return pd.DataFrame.from_records(records)


def speckle_signature(fov_df: pd.DataFrame) -> str:
    """Identifies the inputs of one FOV's speckle scores: mask and channel files, object IDs, bounding boxes."""
    well_fov = fov_df["Metadata_Experiment_WellFOV"].iloc[0]
    digest = hashlib.sha256(well_fov.encode())
    digest.update(f"lag:{SPECKLE_LAG};".encode())
    for kind in ("cell", *SPECKLE_CHANNELS):
        stat = os.stat(volume_path(well_fov, kind))
        digest.update(f"{kind}:{stat.st_size}:{stat.st_mtime_ns};".encode())
    inputs = fov_df[["Metadata_Object_ObjectID"] + BBOX_COLUMNS].astype("float64")
    inputs = inputs.sort_values("Metadata_Object_ObjectID")
    digest.update(np.ascontiguousarray(inputs.to_numpy()).tobytes())
    return digest.hexdigest()


def largest_slice(row: pd.Series, channels: list[str], pad_xy: int = 0) -> tuple:
    """The channels and the cell mask in the z-slice where the cell is largest."""
    well_fov = row["Metadata_Experiment_WellFOV"]
    cell_mask = open_volume(volume_path(well_fov, "cell"))
    z, y, x = object_bbox(row, pad_xy=pad_xy, shape=cell_mask.shape)
    cell = np.asarray(cell_mask[z, y, x]) == row["Metadata_Object_ObjectID"]
    best = int(cell.sum(axis=(1, 2)).argmax())
    images = {
        channel: np.asarray(
            open_volume(volume_path(well_fov, channel))[z.start + best, y, x]
        )
        for channel in channels
    }
    return images, cell[best]


def speckle_scores_for_fov(fov_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in fov_df.iterrows():
        images, cell = largest_slice(row, SPECKLE_CHANNELS)
        records.append(
            {key: row[key] for key in OBJECT_KEYS}
            | {
                f"speckle_score_{channel}": speckle_score(image, cell, SPECKLE_LAG)
                for channel, image in images.items()
            }
        )
    return pd.DataFrame(records)


# ### Metric transforms and axis labels

# In[7]:


def safe_log10(values: pd.Series) -> pd.Series:
    return np.log10(values.clip(lower=1e-4))


def format_metric_value(metric: str, value: float) -> str:
    """A metric value as a person reads it: 40%, 0.5x (half as bright), 0.3."""
    style = TICK_STYLE.get(metric, "plain")
    if style.startswith("log"):
        value = 10**value
    if style.endswith("percent"):
        return f"{100 * value:.3g}%"
    if style.endswith("times"):
        return f"{value:.2g}x"
    return f"{value:.2g}"


def label_metric_axis(ax, metric: str, which: str = "x", fontsize: int = 9):
    """Plain-English label, and tick labels in plain units (log10 values converted back)."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_label_text(
        PLAIN_LABELS.get(metric, SHORT.get(metric, metric)), fontsize=fontsize
    )
    axis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _pos: format_metric_value(metric, v))
    )
    ax.tick_params(axis=which, labelsize=7)


# ### Debris plots

# In[8]:


def get_crop(row: pd.Series, pad_xy: int = 30) -> dict:
    """Crop for one object: from memory, then from crop_cache_dir, then from the TIFFs."""
    return crop_utils.get_crop(
        patient_dir, row, pad_xy, cache_dir=crop_cache_dir, rebuild=REBUILD_CROP_CACHE
    )


def plot_crop_montage(
    df: pd.DataFrame,
    title: str,
    n: int = N_CROPS,
    info_columns: tuple = ("Metadata_CQC_DebrisMarginZ",),
    tag_column: str | None = None,
    sample: bool = True,
    save_name: str | None = None,
    edge_colors: pd.Series | None = None,
    show_status: bool = True,
):
    if len(df) == 0:
        print(f"{title}: no cells to show")
        return None
    subset = (
        df.sample(n=min(n, len(df)), random_state=RANDOM_STATE)
        if sample
        else df.head(n)
    )
    nrows = int(np.ceil(len(subset) / CROP_COLUMNS))
    fig, axes = plt.subplots(
        nrows, CROP_COLUMNS, figsize=(CROP_COLUMNS * 3.6, nrows * 3.9), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (idx, row) in zip(axes.flat, subset.iterrows()):
        crop_utils.draw_crop(ax, get_crop(row))
        header = (
            f"{row['Metadata_Experiment_WellFOV']} #{row['Metadata_Object_ObjectID']}"
        )
        if tag_column is not None and pd.notna(row.get(tag_column)):
            header = f"[{row[tag_column]}] {header}"
        status = (
            " + ".join(
                label
                for label, flag in (
                    ("DEBRIS", "Metadata_cqc_debris"),
                    ("LOW CONTRAST", "Metadata_cqc_no_or_low_contrast_nucleus"),
                    ("SPECKLY", "Metadata_cqc_speckly_channels"),
                )
                if row.get(flag, False)
            )
            or "kept"
        )
        info = ", ".join(
            f"{SHORT.get(col, col.removeprefix('Metadata_CQC_'))}={row[col]:.2f}"
            for col in dict.fromkeys(info_columns)
            if col in row and pd.notna(row[col])
        )
        if not show_status:
            ax.set_title(header, fontsize=7.5, loc="left")
        else:
            ax.set_title(f"{header} | {status}\n{info}", fontsize=7.5, loc="left")
        if edge_colors is not None and idx in edge_colors.index:
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(edge_colors[idx])
                spine.set_linewidth(4)
    fig.suptitle(f"{title} (showing {len(subset)} of {len(df)})", fontsize=11)
    fig.tight_layout()
    if save_name is not None:
        fig.savefig(figure_dir / f"{save_name}.png", dpi=150, bbox_inches="tight")
    return fig


def mark_examples(ax, x: pd.Series, y: pd.Series, fontsize: int = 7):
    for row_index, example in examples_df.iterrows():
        color = EXAMPLE_COLORS[example["group"]]
        ax.scatter(
            x[row_index],
            y[row_index],
            s=70,
            facecolors="none",
            edgecolors=color,
            linewidths=1.6,
            zorder=5,
        )
        ax.annotate(
            example["tag"],
            (x[row_index], y[row_index]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=fontsize,
            weight="bold",
            color=color,
            zorder=6,
        )


def plot_metric_pairs(metrics: list, save_name: str):
    debris = debris_df["Metadata_cqc_debris"]
    n = len(metrics)
    fig, axes = plt.subplots(n, n, figsize=(3.6 * n, 3.6 * n))
    for i, metric_y in enumerate(metrics):
        for j, metric_x in enumerate(metrics):
            ax = axes[i, j]
            x = debris_df[metric_x]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(x.min(), x.max(), 60)
                ax.hist(
                    [x[~debris], x[debris]],
                    bins=bins,
                    stacked=True,
                    color=["lightgrey", "tab:red"],
                    label=["kept", "debris"],
                )
                if metric_x in raw_cutoffs:
                    ax.axvline(
                        raw_cutoffs[metric_x], color="k", linestyle="--", linewidth=1
                    )
                for row_index, example in examples_df.iterrows():
                    ax.axvline(
                        x[row_index],
                        color=EXAMPLE_COLORS[example["group"]],
                        alpha=0.5,
                        linewidth=0.8,
                    )
                if i == 0:
                    ax.legend(fontsize=7)
            else:
                y = debris_df[metric_y]
                ax.scatter(
                    x[~debris],
                    y[~debris],
                    s=3,
                    c="lightgrey",
                    alpha=0.6,
                    rasterized=True,
                )
                ax.scatter(
                    x[debris], y[debris], s=4, c="tab:red", alpha=0.7, rasterized=True
                )
                if metric_x in raw_cutoffs:
                    ax.axvline(
                        raw_cutoffs[metric_x], color="k", linestyle="--", linewidth=1
                    )
                    ax.axvspan(
                        x.min(), raw_cutoffs[metric_x], color="tab:red", alpha=0.06
                    )
                if metric_y in raw_cutoffs:
                    ax.axhline(
                        raw_cutoffs[metric_y], color="k", linestyle="--", linewidth=1
                    )
                    ax.axhspan(
                        y.min(), raw_cutoffs[metric_y], color="tab:red", alpha=0.06
                    )
                mark_examples(ax, x, y)
            # every panel gets plain tick values; only the outer panels carry the axis labels
            label_metric_axis(ax, metric_x, "x")
            if i != n - 1:
                ax.set_xlabel("")
            if i == j:
                ax.set_ylabel("Number of cells" if j == 0 else "", fontsize=9)
            else:
                label_metric_axis(ax, metric_y, "y")
                if j != 0:
                    ax.set_ylabel("")
    fig.suptitle(
        "Debris metrics: grey = kept, red = removed as debris.\n"
        "Dashed line = cutoff; cells in the shaded area below a cutoff are removed.",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(figure_dir / f"{save_name}.png", dpi=150, bbox_inches="tight")
    return fig


def plot_umap(embedding: np.ndarray, name: str):
    x = pd.Series(embedding[:, 0], index=debris_df.index)
    y = pd.Series(embedding[:, 1], index=debris_df.index)
    panels = [("Metadata_cqc_debris", "QC result: any condition")] + [
        (col, col.removeprefix("Metadata_cqc_debris_").removesuffix("_is_outlier"))
        for col in condition_flag_columns
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.2))
    for ax, (flag_col, title) in zip(axes, panels):
        flagged = debris_df[flag_col].astype(bool)
        ax.scatter(
            x[~flagged],
            y[~flagged],
            s=4,
            c="lightgrey",
            alpha=0.6,
            label="passed",
            rasterized=True,
        )
        ax.scatter(
            x[flagged],
            y[flagged],
            s=6,
            c="tab:red",
            alpha=0.8,
            label="failed",
            rasterized=True,
        )
        mark_examples(ax, x, y, fontsize=8)
        ax.set_title(f"{title}\n{int(flagged.sum())} failed of {len(flagged)}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    axes[0].legend(markerscale=3)
    fig.suptitle(f"UMAP ({name.replace('_', ' ')}), coloured by debris QC", fontsize=13)
    fig.tight_layout()
    fig.savefig(figure_dir / f"umap_{name}.png", dpi=150, bbox_inches="tight")
    return fig


# ## Part 1: nucleus QC
# QC is applied in two rounds. A cell can have more than one flag.
# 1. **NaN detection** (`Metadata_cqc_nan_detected`): the object ID or the nucleus volume is missing.
# 2. **Nucleus outliers**, only for cells that passed round 1:
#    - abnormally small or large nuclei, from the nucleus volume
#    - abnormally high mass displacement in the nucleus, which finds segmented background and out-of-focus nuclei
#
# The outlier thresholds are z-scores within the patient. A negative threshold flags cells below the mean, and a positive
# threshold flags cells above the mean. Each patient has its own thresholds, tuned by eye on the flagged nuclei.

# In[9]:


# Per-patient single-cell outlier z-score thresholds. Patients are tuned individually
# by visually inspecting flagged nuclei and adjusting their entry in this file.
sc_outlier_thresholds_path = (
    root_dir
    / "4.processing_image_based_profiles"
    / "data"
    / "qc_thresholds"
    / "single_cell_outlier_thresholds.json"
).resolve(strict=True)
with open(sc_outlier_thresholds_path) as f:
    sc_outlier_thresholds = json.load(f)

if patient not in sc_outlier_thresholds:
    raise ValueError(
        f"No single-cell outlier thresholds configured for patient '{patient}' in "
        f"{sc_outlier_thresholds_path}. Add an entry for this patient before running QC."
    )

patient_sc_thresholds = sc_outlier_thresholds[patient]
print(f"Using single-cell outlier thresholds for {patient}: {patient_sc_thresholds}")

# flag column: (feature, z-score threshold)
NUCLEUS_OUTLIERS = {
    "Metadata_cqc_small_nuclei_outlier": (
        "Nuclei_NoChannel_VolumeSizeShape_Volume",
        patient_sc_thresholds["small_nuclei_volume"],
    ),
    "Metadata_cqc_large_nuclei_outlier": (
        "Nuclei_NoChannel_VolumeSizeShape_Volume",
        patient_sc_thresholds["large_nuclei_volume"],
    ),
    "Metadata_cqc_mass_displacement_outlier": (
        "Nuclei_DNA_Intensity_MassDisplacement",
        patient_sc_thresholds["high_mass_displacement"],
    ),
}


# In[10]:


sc_profiles_df = pd.read_parquet(sc_anno_path)
metadata_columns = [col for col in sc_profiles_df.columns if "Metadata" in col]
print(sc_profiles_df.shape)

# Round 1: cells with no object ID or no nucleus volume cannot be evaluated
sc_profiles_df["Metadata_cqc_nan_detected"] = (
    sc_profiles_df[
        ["Metadata_Object_ObjectID", "Nuclei_NoChannel_VolumeSizeShape_Volume"]
    ]
    .isna()
    .any(axis=1)
)

# Round 2: nucleus outliers, among the cells that passed round 1
evaluated_df = sc_profiles_df.loc[~sc_profiles_df["Metadata_cqc_nan_detected"]]
for flag_column, (feature, threshold) in NUCLEUS_OUTLIERS.items():
    outliers = find_outliers(
        df=evaluated_df,
        metadata_columns=metadata_columns + ["Metadata_cqc_nan_detected"],
        feature_thresholds={feature: threshold},
    )
    sc_profiles_df[flag_column] = sc_profiles_df.index.isin(outliers.index)

nucleus_flag_columns = ["Metadata_cqc_nan_detected", *NUCLEUS_OUTLIERS]
failed = sc_profiles_df[nucleus_flag_columns].any(axis=1)
print(
    f"Cells that fail nucleus QC: {failed.sum()} of {len(failed)} ({failed.mean():.1%})"
)
sc_profiles_df[nucleus_flag_columns].sum()


# ### View nuclei in 3D to tune this patient's thresholds
# #### Small nuclei outliers

# In[11]:


if in_notebook:
    show_nuclei(
        sc_profiles_df.loc[sc_profiles_df["Metadata_cqc_small_nuclei_outlier"]],
        ["Nuclei_NoChannel_VolumeSizeShape_Volume"],
    )


# #### Large nuclei outliers

# In[12]:


if in_notebook:
    show_nuclei(
        sc_profiles_df.loc[sc_profiles_df["Metadata_cqc_large_nuclei_outlier"]],
        ["Nuclei_NoChannel_VolumeSizeShape_Volume"],
    )


# #### High mass displacement outliers

# In[13]:


show_nuclei(
    sc_profiles_df.loc[sc_profiles_df["Metadata_cqc_mass_displacement_outlier"]],
    ["Nuclei_DNA_Intensity_MassDisplacement"],
)


# #### Random nuclei, with their flags

# In[14]:


show_nuclei(
    sc_profiles_df.loc[~sc_profiles_df["Metadata_cqc_nan_detected"]],
    list(NUCLEUS_OUTLIERS) + ["Nuclei_NoChannel_VolumeSizeShape_Volume"],
)


# ## Part 2: debris, nucleus contrast and speckle filters
# ### Debris filter
# Flag **debris**: segmented "cells" that lack a nucleus, or that appear to lack one.
#
# 1. Nucleus-presence metrics are computed per cell and stored as **`Metadata_CQC_*`** columns.
# 2. **cosmicqc** (`label_outliers`) flags cells whose metrics fall past a z-score cutoff. The result is a
#    **CytoDataFrame** with one `Metadata_cqc_debris_<condition>_is_outlier` column per condition,
#    and `Metadata_cqc_debris` set when any condition fires.
# 3. The cutoffs are checked visually in part 4:
#    - every metric plotted against every other metric, with the keep/remove cutoff on each axis
#    - UMAPs (all morphology features, and CQC-metric space) coloured by QC passed/failed
#    - image crops of failed and passed cells, and of really good, borderline and really bad cells.
#      These example cells are marked by name on **every** UMAP and metric plot.
#
# Only rule-based cutoffs are used, with no machine-learning models: a fixed z-score rule is easier to
# check and to apply the same way to every patient. The z-scores are computed **within one patient** (this notebook runs once
# per patient), so the rule (z < -2) is the same for all patients but the raw cutoff it gives is not.
#
# ### Metrics (`Metadata_CQC_*`)
# Cells and nuclei share an object ID, so a missing nucleus shows up as a mismatch between a cell and its own nucleus.
#
# **These metrics are computed in this notebook. They are not features extracted by the profiling step.**
# Metrics marked *(masks)* are measured here from the segmentation masks. All the others are derived from
# features and object locations that are already in the profiles (for example, nucleus volume / cell volume).
#
# | Metric | Debris looks like | Used as a cutoff |
# |---|---|---|
# | `NucleusInCellFraction` (masks) | the cell's own nucleus is mostly **outside** the cell | yes |
# | `Log10NucleusDNAIntensityRelativeToFOV` | the "nucleus" is dark compared with the other nuclei in the FOV | yes |
# | `Log10NucleusToCellVolumeRatio` | the nucleus fills only a tiny part of the cell | yes |
# | `Log10DNAFractionInNucleus` | little of the cell's DNA signal is inside the nucleus | yes |
# | `NucleusCentroidOffset` | nucleus centroid far from the cell centroid (in cell diameters) | no, diagnostic |
# | `OtherNucleiOccupancy` (masks) | the cell holds *other* nuclei | no, diagnostic |
# | `Log10NucleusToCytoplasmDNAContrast` | no DNA enrichment in the nucleus vs cytoplasm | no, see note |
#
# **Why nucleus/cytoplasm DNA contrast is not a cutoff:** when the cell mask is barely larger than the nucleus,
# the "cytoplasm" is a thin rim that carries the same DNA signal as the nucleus. The contrast is then near 1
# for many *real* nuclei. Comparing nuclear DNA with the other nuclei in the same FOV avoids this.
# The **nucleus contrast filter** (below) also avoids it: it compares the nucleus with a ring of fixed width outside it,
# not with the cytoplasm mask.
#
# ### Cells to score
# Cells with NaN in the key columns (`Metadata_cqc_nan_detected`) cannot be scored and are left out.

# In[15]:


sc_df = sc_profiles_df.loc[~sc_profiles_df["Metadata_cqc_nan_detected"]].reset_index(
    drop=True
)
print(sc_df.shape)

resolution_um = {
    axis: float(sc_df[f"Metadata_Microscopy_{axis}ResolutionUm"].iloc[0])
    for axis in "XYZ"
}
print(f"Voxel size (um): {resolution_um}")


# ### Compute the `Metadata_CQC_*` metrics
# #### Mask-based metrics
# Measured on each cell's own label in the cell and nuclei masks. The nucleus contrast also needs the DNA image.
# The first run reads every FOV's masks and DNA image (slow over the mount). The result is cached per FOV,
# and a FOV is measured again when its mask or DNA files, object IDs or bounding boxes change.

# In[16]:


# cached metrics are reused only for FOVs whose masks, DNA image, object IDs and bounding boxes are unchanged
cached_fovs = {}
if mask_feature_cache_path.exists():
    cached_df = pd.read_parquet(mask_feature_cache_path)
    # caches written before the signature was added cannot be checked, so they are not used
    if "mask_signature" in cached_df.columns:
        cached_fovs = dict(list(cached_df.groupby("mask_signature")))

fov_groups = list(sc_df.groupby("Metadata_Experiment_WellFOV"))
# check every file now, not after an hour of measuring
missing_files = [
    path
    for well_fov, _ in fov_groups
    for kind in ("cell", "nuclei", "DNA", *SPECKLE_CHANNELS)
    if not os.path.exists(path := volume_path(well_fov, kind))
]
if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} mask or image files of {patient} do not exist, for example "
        f"{missing_files[:3]}. If a FOV folder has a wrong name, add it to FOV_CORRECTIONS in "
        "utils/src/image_analysis_3D/file_utils/fov_corrections.py."
    )
frames = []
n_measured = 0
for i, (_, fov_df) in enumerate(fov_groups, start=1):
    signature = mask_signature(fov_df)
    if signature in cached_fovs:
        frames.append(cached_fovs[signature])
    else:
        frames.append(mask_features_for_fov(fov_df).assign(mask_signature=signature))
        n_measured += 1
        if n_measured % 10 == 0:
            print(f"{i}/{len(fov_groups)} FOVs done")
mask_features_df = pd.concat(frames, ignore_index=True)
if n_measured:
    mask_features_df.to_parquet(mask_feature_cache_path, index=False)
print(
    f"Mask metrics: {n_measured} FOVs measured, {len(fov_groups) - n_measured} from the cache"
)

mask_features_aligned = sc_df[OBJECT_KEYS].merge(
    mask_features_df, on=OBJECT_KEYS, how="left"
)
assert len(mask_features_aligned) == len(sc_df)


# #### All metrics
# Four of the metrics are ratios, and they are log10-transformed before cosmicqc computes z-scores.
#
# cosmicqc works on skewed features, and skew alone is not the problem. The problem is the **direction**: debris is in
# the *low* tail of these ratios, but the long tail is on the *high* side (a few objects have a nucleus many times
# larger than their cell). Those few objects inflate the standard deviation so much that "2 SD below the mean" is
# a **negative ratio** for nucleus / cell volume and for DNA fraction, in every patient. No cell can be below that,
# so the condition would never flag anything. On the log10 scale the cutoff is a small positive ratio
# (about 3% for nucleus / cell volume in NF0014_T1).

# In[17]:


nuc_mean_dna = sc_df["Nuclei_DNA_Intensity_MeanIntensity"]
fov_median_nuc_dna = nuc_mean_dna.groupby(
    sc_df["Metadata_Experiment_WellFOV"]
).transform("median")
offset_um = np.sqrt(
    sum(
        (
            (
                sc_df[f"Metadata_Location_Nuclei_Center{axis}"]
                - sc_df[f"Metadata_Location_Cell_Center{axis}"]
            )
            * resolution_um[axis]
        )
        ** 2
        for axis in "XYZ"
    )
)

cqc_metrics_df = pd.DataFrame(
    {
        "Metadata_CQC_NucleusInCellFraction": mask_features_aligned[
            "nucleus_in_cell_fraction"
        ],
        "Metadata_CQC_Log10NucleusDNAIntensityRelativeToFOV": safe_log10(
            nuc_mean_dna / fov_median_nuc_dna
        ),
        "Metadata_CQC_Log10NucleusToCellVolumeRatio": safe_log10(
            sc_df["Nuclei_NoChannel_VolumeSizeShape_Volume"]
            / sc_df["Cell_NoChannel_VolumeSizeShape_Volume"]
        ),
        "Metadata_CQC_Log10DNAFractionInNucleus": safe_log10(
            sc_df["Nuclei_DNA_Intensity_IntegratedIntensity"]
            / sc_df["Cell_DNA_Intensity_IntegratedIntensity"]
        ),
        "Metadata_CQC_NucleusCentroidOffset": offset_um
        / sc_df["Cell_NoChannel_VolumeSizeShape_EquivalentDiameter"],
        "Metadata_CQC_OtherNucleiOccupancy": mask_features_aligned[
            "other_nuclei_occupancy"
        ],
        "Metadata_CQC_Log10NucleusToCytoplasmDNAContrast": safe_log10(
            nuc_mean_dna / sc_df["Cytoplasm_DNA_Intensity_MeanIntensity"]
        ),
    },
    index=sc_df.index,
).replace([np.inf, -np.inf], np.nan)

# scipy's zscore (used by cosmicqc) returns all-NaN for a column with any NaN, so fill with the median
print("NaN per metric before filling:")
print(cqc_metrics_df.isna().sum())
cqc_metrics_df = cqc_metrics_df.fillna(cqc_metrics_df.median())

CQC_METRICS = list(cqc_metrics_df.columns)
# short names for plot labels
SHORT = {
    "Metadata_CQC_NucleusInCellFraction": "nucleus in cell",
    "Metadata_CQC_Log10NucleusDNAIntensityRelativeToFOV": "log10 nuc DNA / FOV median",
    "Metadata_CQC_Log10NucleusToCellVolumeRatio": "log10 nuc / cell volume",
    "Metadata_CQC_Log10DNAFractionInNucleus": "log10 DNA fraction in nuc",
    "Metadata_CQC_NucleusCentroidOffset": "centroid offset",
    "Metadata_CQC_OtherNucleiOccupancy": "other nuclei in cell",
    "Metadata_CQC_Log10NucleusToCytoplasmDNAContrast": "log10 nuc / cyto DNA",
}
# plain-English axis labels for the metric plots, with the direction that looks like debris
PLAIN_LABELS = {
    "Metadata_CQC_NucleusInCellFraction": "How much of the nucleus is inside its cell\n(low = nucleus outside the cell)",
    "Metadata_CQC_Log10NucleusDNAIntensityRelativeToFOV": "Nucleus DNA brightness vs a typical nucleus\nin the same image (low = dim, empty nucleus)",
    "Metadata_CQC_Log10NucleusToCellVolumeRatio": "Nucleus size as a share of cell size\n(low = tiny nucleus in a big cell)",
    "Metadata_CQC_Log10DNAFractionInNucleus": "Share of the cell's DNA signal inside the nucleus\n(low = DNA is not in the nucleus)",
    "Metadata_CQC_NucleusCentroidOffset": "Distance between nucleus and cell centres\n(in cell diameters; high = off-centre)",
    "Metadata_CQC_OtherNucleiOccupancy": "Share of the cell covered by other cells' nuclei\n(high = cell overlaps neighbours)",
    "Metadata_CQC_Log10NucleusToCytoplasmDNAContrast": "Nucleus DNA brightness vs the cytoplasm\n(low = no brighter than the cytoplasm)",
}
# how the tick values are shown: log10 metrics are converted back to plain numbers
TICK_STYLE = {
    "Metadata_CQC_NucleusInCellFraction": "percent",
    "Metadata_CQC_Log10NucleusDNAIntensityRelativeToFOV": "log_times",
    "Metadata_CQC_Log10NucleusToCellVolumeRatio": "log_percent",
    "Metadata_CQC_Log10DNAFractionInNucleus": "log_percent",
    "Metadata_CQC_NucleusCentroidOffset": "plain",
    "Metadata_CQC_OtherNucleiOccupancy": "percent",
    "Metadata_CQC_Log10NucleusToCytoplasmDNAContrast": "log_times",
}

cqc_metrics_df.describe(percentiles=[0.01, 0.05, 0.5]).T


# ### Flag debris with cosmicqc
# Each condition is one metric with a z-score cutoff (negative = flag below the mean).
# A cell is debris when **any** condition fires.
#
# **The -2 cutoffs are not optimized.** They are one starting value for every metric and patient, checked by eye on the
# crops of part 4. Because z-scores are relative to the patient's own cells, a patient with many bad segmentations gets a
# *looser* raw cutoff: in SARCO219_T2 a nucleus must be less than about 4% inside its cell to be flagged, against about
# 49% in NF0014_T1. These flags remove cells in step 8, so check the figures of part 4 for each patient. Per-patient cutoffs, or fixed raw
# cutoffs, would make the filter more even between patients.
#
# `label_outliers` drops every `Metadata_cqc_*` column of its input, so it runs on the object keys and the
# `Metadata_CQC_*` metrics only, and its result is merged back. The flags of part 1 are kept.

# In[18]:


DEBRIS_CONDITIONS = {
    "debris_nucleus_outside_cell": {"Metadata_CQC_NucleusInCellFraction": -2.0},
    "debris_dim_nucleus": {"Metadata_CQC_Log10NucleusDNAIntensityRelativeToFOV": -2.0},
    "debris_small_nucleus_for_cell": {
        "Metadata_CQC_Log10NucleusToCellVolumeRatio": -2.0
    },
    "debris_little_dna_in_nucleus": {"Metadata_CQC_Log10DNAFractionInNucleus": -2.0},
}
RULE_METRICS = [
    metric for condition in DEBRIS_CONDITIONS.values() for metric in condition
]

cqc_input = CytoDataFrame(data=pd.concat([sc_df[OBJECT_KEYS], cqc_metrics_df], axis=1))
debris_cdf = label_outliers(
    df=cqc_input,
    feature_thresholds=DEBRIS_CONDITIONS,
    include_threshold_scores=True,
)

condition_flag_columns = [
    f"Metadata_cqc_{name}_is_outlier" for name in DEBRIS_CONDITIONS
]
zscore_columns = {
    metric: f"Metadata_cqc_{name}_{metric}_zscore"
    for name, condition in DEBRIS_CONDITIONS.items()
    for metric in condition
}

# raw-scale cutoff for each metric (z-score cutoff converted back with the same mean/std cosmicqc uses)
raw_cutoffs = {
    metric: float(
        cqc_metrics_df[metric].mean() + z * cqc_metrics_df[metric].std(ddof=0)
    )
    for condition in DEBRIS_CONDITIONS.values()
    for metric, z in condition.items()
}
print("Cutoffs (cells below are removed):")
for metric, cutoff in raw_cutoffs.items():
    print(
        f"  {PLAIN_LABELS[metric].splitlines()[0]:<52} below {format_metric_value(metric, cutoff)}"
    )

debris_df = pd.concat(
    [sc_df, pd.DataFrame(debris_cdf).drop(columns=OBJECT_KEYS)], axis=1
)
debris_df["Metadata_cqc_debris"] = debris_df[condition_flag_columns].any(axis=1)
# distance of the worst metric from its cutoff, in z units: below 0 = failed
debris_df["Metadata_CQC_DebrisMarginZ"] = pd.concat(
    [
        debris_df[zscore_columns[m]] - DEBRIS_CONDITIONS[name][m]
        for name, condition in DEBRIS_CONDITIONS.items()
        for m in condition
    ],
    axis=1,
).min(axis=1)

print()
print(debris_df[condition_flag_columns + ["Metadata_cqc_debris"]].sum())
print(
    f"\nDebris: {debris_df['Metadata_cqc_debris'].mean():.1%} of {len(debris_df)} cells"
)


# In[19]:


# The labelled result is a CytoDataFrame; its display options carry the cosmicqc cutoffs
print(type(debris_cdf).__name__, debris_cdf._custom_attrs.get("display_options"))


# In[20]:


print("How many conditions fire per debris cell:")
print(
    debris_df.loc[debris_df["Metadata_cqc_debris"], condition_flag_columns]
    .sum(axis=1)
    .value_counts()
    .sort_index()
)
print("\nOverlap with the nucleus QC flags (debris cells that also carry each flag):")
debris_df.loc[debris_df["Metadata_cqc_debris"], list(NUCLEUS_OUTLIERS)].sum()


# ### Flag missing and low-contrast nuclei
# The debris conditions compare a nucleus with its own cell or with the other nuclei of the FOV. Neither finds a
# "nucleus" drawn on background or haze when most nuclei in the FOV are like that. This filter checks each nucleus against
# the DNA signal right next to it:
#
# **contrast = (mean DNA in the nucleus - mean DNA in the ring) / standard deviation of the ring**
#
# The ring starts 0.5 um outside the nucleus, is 2 um wide, and leaves out all other nuclei.
# `Metadata_cqc_no_or_low_contrast_nucleus` is True when:
# - **there is no nucleus**: the nuclei mask has no voxel with the cell's object ID (contrast is set to 0), or
# - **the contrast is below `MIN_NUCLEUS_CONTRAST`** (1.0): the nucleus is less than one background standard deviation
#   brighter than its surroundings.
#
# Cells with a missing nucleus volume are not scored here: `Metadata_cqc_nan_detected` already removes them.
# A nucleus with almost no background around it (contrast is NaN) cannot be measured, and is **not** flagged.
#
# **The cutoff is a fixed value, not a z-score.** When most nuclei of a patient have low contrast, the patient's mean is
# low too, and a z-score cutoff flags nothing. The value 1.0 was chosen by eye on crops from 12 FOVs of each of
# NF0014_T1, NF0021_T1, NF0037_T1_CQ1 and SARCO219_T2. Check it in part 4 for each patient.

# In[21]:


debris_df["Metadata_CQC_NucleusContrast"] = mask_features_aligned[
    "nucleus_contrast"
].to_numpy()
no_nucleus = mask_features_aligned["nucleus_voxels"].to_numpy() == 0
# NaN < cutoff is False: a nucleus that cannot be measured is not flagged
debris_df["Metadata_cqc_no_or_low_contrast_nucleus"] = (
    debris_df["Metadata_CQC_NucleusContrast"] < MIN_NUCLEUS_CONTRAST
)

low_contrast = debris_df["Metadata_cqc_no_or_low_contrast_nucleus"]
already_flagged = debris_df[[*NUCLEUS_OUTLIERS, "Metadata_cqc_debris"]].any(axis=1)
print(f"No nucleus in the mask: {no_nucleus.sum()}")
print(
    f"Nucleus contrast below {MIN_NUCLEUS_CONTRAST}: {(low_contrast & ~no_nucleus).sum()}"
)
print(
    f"Contrast not measurable (not flagged): {debris_df['Metadata_CQC_NucleusContrast'].isna().sum()}"
)
print(
    f"Flagged: {low_contrast.sum()} of {len(debris_df)} cells ({low_contrast.mean():.1%}), "
    f"of which {(low_contrast & ~already_flagged).sum()} pass every other filter"
)
debris_df["Metadata_CQC_NucleusContrast"].describe(percentiles=[0.01, 0.05, 0.25, 0.5])


# ### Flag cells with speckly channels
# When a channel has no visible signal in a cell, its features measure camera noise. This filter finds those channels.
#
# **speckle score = correlation between pixels 2 pixels apart, inside the cell**
#
# It is measured for DNA, ER, AGP and Mito, in the z-slice where the cell is largest. Real structure is wider than
# 2 pixels, so the score is near 1. Noise is different in every pixel, so the score is near 0. A dim signal is lost in
# the noise, so the score also falls when a channel gets dim.
#
# - `Metadata_cqc_speckly_<channel>` is True when the score is below `MIN_SPECKLE_SCORE` (0.2). **These four flags do not remove
#   cells.** They show which channels of a kept cell are not usable.
# - `Metadata_cqc_speckly_channels` is True when at least `MIN_SPECKLY_CHANNELS` (2) channels are speckly. **Step 8 removes these
#   cells.**
#
# A cell that is too small to score is **not** flagged.
#
# **The cutoff is a fixed value, not a z-score**, for the same reason as the nucleus contrast. The value 0.2 was chosen by eye on
# crops from up to 8 FOVs of each of 12 patients. One speckly channel does not remove a cell, because in
# SARCO219_T2 the DNA was speckly in 90% of those cells.
#
# **Problems of a whole patient are only printed.** The cell below warns when a channel is speckly in most cells, or when it is
# almost empty: a median of 2 grey levels or less (the images have 8-bit values times 257). An almost empty channel can
# pass the speckle score, because the few pixels that are not 0 can be next to each other. No features are changed.

# In[22]:


cached_speckle = {}
if speckle_cache_path.exists():
    cached_speckle = dict(
        list(pd.read_parquet(speckle_cache_path).groupby("speckle_signature"))
    )

frames = []
n_measured = 0
for i, (_, fov_df) in enumerate(fov_groups, start=1):
    signature = speckle_signature(fov_df)
    if signature in cached_speckle:
        frames.append(cached_speckle[signature])
    else:
        frames.append(
            speckle_scores_for_fov(fov_df).assign(speckle_signature=signature)
        )
        n_measured += 1
        if n_measured % 10 == 0:
            print(f"{i}/{len(fov_groups)} FOVs done")
speckle_df = pd.concat(frames, ignore_index=True)
if n_measured:
    speckle_df.to_parquet(speckle_cache_path, index=False)
print(
    f"Speckle scores: {n_measured} FOVs measured, {len(fov_groups) - n_measured} from the cache"
)

speckle_aligned = sc_df[OBJECT_KEYS].merge(speckle_df, on=OBJECT_KEYS, how="left")
assert len(speckle_aligned) == len(debris_df)

speckle_flag_columns = [f"Metadata_cqc_speckly_{ch}" for ch in SPECKLE_CHANNELS]
for channel, flag_column in zip(SPECKLE_CHANNELS, speckle_flag_columns):
    score = speckle_aligned[f"speckle_score_{channel}"].to_numpy()
    debris_df[f"Metadata_CQC_SpeckleScore{channel}"] = score
    # NaN < cutoff is False: a cell that is too small to score is not flagged
    debris_df[flag_column] = score < MIN_SPECKLE_SCORE
speckly = debris_df[speckle_flag_columns].sum(axis=1) >= MIN_SPECKLY_CHANNELS
debris_df["Metadata_cqc_speckly_channels"] = speckly

already_flagged = debris_df[
    [
        *NUCLEUS_OUTLIERS,
        "Metadata_cqc_debris",
        "Metadata_cqc_no_or_low_contrast_nucleus",
    ]
].any(axis=1)
print(
    f"{MIN_SPECKLY_CHANNELS} or more speckly channels: {speckly.sum()} of {len(debris_df)} cells "
    f"({speckly.mean():.1%}), of which {(speckly & ~already_flagged).sum()} pass every other filter"
)
for channel, flag_column in zip(SPECKLE_CHANNELS, speckle_flag_columns):
    if debris_df[flag_column].mean() > 0.5:
        print(
            f"WARNING: {channel} is speckly in {debris_df[flag_column].mean():.0%} of the cells of {patient}"
        )
    grey_level = sc_df[f"Cell_{channel}_Intensity_MedianIntensity"].median() / 257
    if grey_level <= 2:
        print(
            f"WARNING: {channel} is almost empty in {patient}: a typical cell has grey level {grey_level:.0f} of 255"
        )
debris_df[[*speckle_flag_columns, "Metadata_cqc_speckly_channels"]].agg(["sum", "mean"])


# ## Part 3: save the flags
# ### Single-cell profile
# The flags of part 2 are added to the flags of part 1. Cells with missing values were not scored, so their part 2 flags are
# False, but `Metadata_cqc_nan_detected` already removes them.

# In[23]:


part2_flag_columns = [
    "Metadata_cqc_debris",
    *condition_flag_columns,
    "Metadata_cqc_no_or_low_contrast_nucleus",
    *speckle_flag_columns,
    "Metadata_cqc_speckly_channels",
]
scored_index = sc_profiles_df.index[~sc_profiles_df["Metadata_cqc_nan_detected"]]
assert len(scored_index) == len(debris_df)
for col in part2_flag_columns:
    sc_profiles_df[col] = (
        pd.Series(debris_df[col].to_numpy(dtype=bool), index=scored_index)
        .reindex(sc_profiles_df.index, fill_value=False)
        .astype(bool)
    )
cqc_columns = nucleus_flag_columns + part2_flag_columns

sc_profiles_df.to_parquet(sc_qc_path, index=False)

check_qc_flags(sc_profiles_df.columns, sc_qc_path.name)
check_qc_parts(sc_profiles_df, sc_qc_path.name)
removed = sc_profiles_df[list(QC_FILTERS)].any(axis=1)
print(
    f"Cells that step 8 removes: {removed.sum()} of {len(removed)} ({removed.mean():.1%})"
)
sc_profiles_df[cqc_columns].sum()


# ### Copy the flags to the deep-learning profiles
# QC is not run on the deep-learning features themselves. Each deep-learning row takes the flags of the same object in the
# single-cell profile. Rows with no handcrafted counterpart keep NaN flags (NaN is **not** "passed QC"), and the step
# fails if more than 10% of a profile's rows are unmatched.
#
# Organoid profiles are not part of this step: there is no organoid QC, so there are no organoid
# flags to propagate. Step 8 reads the organoid profiles directly from `3.annotated_profiles/`.
#
# #### Join key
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
# #### Notes on unmatched rows
# After the key fixes above, 0-2.4% of the deep-learning rows per patient have no row in the handcrafted profile: the deep-learning
# and handcrafted pipelines kept slightly different objects. No CQC flags can be propagated
# to them, so they keep all CQC columns as NaN. Downstream users should be aware that
# NaN CQC ≠ "passed QC" for these objects.
#
# **How to handle them:** treat these rows as *not assessed*. The deep-learning features themselves are not known to be
# wrong, but nothing has checked the segmentation behind them. Exclude them by default from analyses that need QC'd
# objects, for example `df[df["Metadata_cqc_nan_detected"].notna()]`, and keep them only when QC does not matter.
#
# **Step 8 keeps them in the normalized profiles**, because it drops a row only when a flag is True. It does not use
# them in the DMSO normalization reference, which needs every flag to be explicitly False.
#
# Resolving this mismatch requires upstream investigation:
# - Identify why each pipeline keeps objects the other drops
# - Determine whether equivalent QC criteria can be applied to SAM-Med outputs
#   directly

# In[24]:


for profile_name in DL_PROFILES:
    dl_anno_path = anno_dir / f"{profile_name}_anno.parquet"
    if not dl_anno_path.exists():
        print(f"{profile_name}: no annotated profile for this patient, skipped")
        continue
    propagate_cqc(
        source_df=sc_profiles_df,
        target_df=pd.read_parquet(dl_anno_path),
        cqc_cols=cqc_columns,
        source_name="single-cell profile",
        target_name=profile_name,
    ).to_parquet(qc_dir / f"{profile_name}_flagged_outliers.parquet", index=False)


# ## Part 4: check the cutoffs of part 2
# Figures only. They show the filters of part 2, not the nucleus QC of part 1. The nucleus contrast filter is first, then
# the speckle filter and the debris filter.

# ### Nucleus contrast filter
# The distribution of the contrast with the cutoff, then crops on either side of the cutoff. DNA is in **grey/white**, AGP
# in **magenta**, the cell outline in **yellow** and the nucleus outline in **red**. If the flagged crops show real nuclei, lower
# `MIN_NUCLEUS_CONTRAST`. If the crops just above the cutoff show no nucleus, raise it.

# In[25]:


if in_notebook:
    contrast = debris_df["Metadata_CQC_NucleusContrast"]
    fig, ax = plt.subplots(figsize=(7, 4))
    # the long tail of very bright nuclei goes in the last bin
    ax.hist(contrast.dropna().clip(upper=10), bins=80, color="lightgrey")
    ax.axvline(MIN_NUCLEUS_CONTRAST, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel(
        "Nucleus DNA contrast with the background around it\n"
        "(background standard deviations; last bin = 10 or more)"
    )
    ax.set_ylabel("Number of cells")
    ax.set_title(
        f"{patient}: {low_contrast.sum()} of {len(debris_df)} cells below the cutoff (dashed)"
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "nucleus_contrast.png", dpi=150)
    plt.show()

    plot_crop_montage(
        debris_df.loc[low_contrast],
        f"No nucleus, or nucleus contrast < {MIN_NUCLEUS_CONTRAST}",
        info_columns=("Metadata_CQC_NucleusContrast",),
        save_name="failed_nucleus_contrast",
    )
    plt.show()
    plot_crop_montage(
        debris_df.loc[
            contrast[contrast >= MIN_NUCLEUS_CONTRAST].nsmallest(N_CROPS).index
        ],
        "Nucleus contrast just above the cutoff",
        info_columns=("Metadata_CQC_NucleusContrast",),
        sample=False,
        save_name="passed_nucleus_contrast_borderline",
    )
    plt.show()


# ### Speckle filter
# The distribution of the score of each channel with the cutoff, then single z-slices of the cells closest to the cutoff: four
# below it (red titles) and four above it. If the flagged cells show real structure, lower `MIN_SPECKLE_SCORE`. If the cells above
# the cutoff are only noise, raise it.

# In[26]:


if in_notebook:
    fig, axes = plt.subplots(
        1, len(SPECKLE_CHANNELS), figsize=(4 * len(SPECKLE_CHANNELS), 3.5)
    )
    for ax, channel, flag_column in zip(axes, SPECKLE_CHANNELS, speckle_flag_columns):
        ax.hist(
            debris_df[f"Metadata_CQC_SpeckleScore{channel}"].dropna(),
            bins=np.linspace(-0.2, 1, 61),
            color="lightgrey",
        )
        ax.axvline(MIN_SPECKLE_SCORE, color="k", linestyle="--", linewidth=1)
        ax.set_title(f"{channel}: {debris_df[flag_column].mean():.0%} of cells speckly")
        ax.set_xlabel("Speckle score (0 = noise, 1 = structure)")
    axes[0].set_ylabel("Number of cells")
    fig.suptitle(f"{patient}: {speckly.sum()} of {len(debris_df)} cells flagged")
    fig.tight_layout()
    fig.savefig(figure_dir / "speckle_scores.png", dpi=150)
    plt.show()

    fig, axes = plt.subplots(
        len(SPECKLE_CHANNELS), 8, figsize=(18, 2.5 * len(SPECKLE_CHANNELS))
    )
    for ax in axes.flat:
        ax.axis("off")
    for axes_row, channel in zip(axes, SPECKLE_CHANNELS):
        score = debris_df[f"Metadata_CQC_SpeckleScore{channel}"]
        below = score[score < MIN_SPECKLE_SCORE].nlargest(4).index[::-1]
        above = score[score >= MIN_SPECKLE_SCORE].nsmallest(4).index
        for ax, row_index in [*zip(axes_row[:4], below), *zip(axes_row[4:], above)]:
            row = debris_df.loc[row_index]
            image, mask = largest_slice(row, [channel], pad_xy=10)
            ax.imshow(crop_utils.normalize_for_display(image[channel]), cmap="gray")
            ax.contour(mask, levels=[0.5], colors="yellow", linewidths=0.7)
            ax.set_title(
                f"{channel} {score[row_index]:.2f}\n{row['Metadata_Experiment_WellFOV']} "
                f"object {int(row['Metadata_Object_ObjectID'])}",
                fontsize=8,
                color="tab:red" if score[row_index] < MIN_SPECKLE_SCORE else "black",
            )
    fig.tight_layout()
    fig.savefig(figure_dir / "speckle_borderline.png", dpi=150)
    plt.show()


# ### Example cells: really good, borderline, really bad
# Picked by `Metadata_CQC_DebrisMarginZ`, the distance of a cell's worst metric from its cutoff (in z units):
# - **G1-G4 (good)**: random picks from the top 10% (every metric well clear of its cutoff)
# - **M1-M4 (borderline)**: the two cells that pass closest to a cutoff and the two that fail closest to one
# - **B1-B4 (bad)**: random picks from the bottom 3%
#
# These 12 cells are marked by name on every UMAP and metric plot below.

# In[27]:


margin = debris_df["Metadata_CQC_DebrisMarginZ"]
good_idx = (
    margin[margin >= margin.quantile(0.90)]
    .sample(4, random_state=RANDOM_STATE)
    .sort_values(ascending=False)
    .index
)
bad_idx = (
    margin[margin <= margin.quantile(0.03)]
    .sample(4, random_state=RANDOM_STATE)
    .sort_values()
    .index
)
middle_idx = (
    margin[margin >= 0].nsmallest(2).index.append(margin[margin < 0].nlargest(2).index)
)

EXAMPLE_COLORS = {"good": "tab:green", "middle": "tab:orange", "bad": "black"}
example_rows = []
for group, prefix, idx in (
    ("good", "G", good_idx),
    ("middle", "M", middle_idx),
    ("bad", "B", bad_idx),
):
    for i, row_index in enumerate(idx, start=1):
        example_rows.append(
            {"row_index": row_index, "group": group, "tag": f"{prefix}{i}"}
        )
examples_df = pd.DataFrame(example_rows).set_index("row_index")
debris_df["example_tag"] = examples_df["tag"]
examples_df.join(
    debris_df[
        OBJECT_KEYS
        + ["Metadata_CQC_DebrisMarginZ", "Metadata_cqc_debris"]
        + RULE_METRICS
    ]
)


# ### Crop montages: how to read them
# One panel per cell: DNA in **grey/white**, AGP in **magenta**, maximum projection over the cell's z-range.
# Outlines: **yellow** = this cell's mask, **red** = this cell's own nucleus mask.
# A real cell has a bright DNA blob inside the red outline, and the red outline sits inside the yellow one.

# #### Crops of the example cells
# Rows: good (top), borderline (middle), bad (bottom). The frame colour matches the markers in the plots below.
# Saved as `figures/debris_filter/{patient}/examples_good_middle_bad.png` when this is run as a notebook (not as a script).

# In[28]:


example_cells = debris_df.loc[examples_df.index]
if in_notebook:
    plot_crop_montage(
        example_cells,
        "Example cells: good (G), borderline (M), bad (B)",
        tag_column="example_tag",
        sample=False,
        info_columns=(
            "Metadata_CQC_DebrisMarginZ",
            "Metadata_CQC_NucleusInCellFraction",
            "Metadata_CQC_Log10NucleusDNAIntensityRelativeToFOV",
        ),
        edge_colors=examples_df["group"].map(EXAMPLE_COLORS),
        save_name="examples_good_middle_bad",
    )
    plt.show()


# ### Every metric against every other metric
# - **Diagonal**: the distribution of the metric, kept (grey) and debris (red), with the cutoff (dashed).
# - **Below the diagonal**: one metric against another, with the cutoff of each axis's metric. The shaded
#   band is the region that metric removes.
# - The example cells are marked by tag (green = good, orange = borderline, black = bad).

# In[29]:


if in_notebook:
    plot_metric_pairs(RULE_METRICS, "metric_pairs_cutoff_metrics")
    plt.show()


# #### Diagnostic metrics (no cutoff)
# How the metrics that are *not* cutoffs separate the debris that the cutoffs find.

# In[30]:


diagnostic_metrics = [m for m in CQC_METRICS if m not in RULE_METRICS]
if in_notebook:
    fig, axes = plt.subplots(
        1, len(diagnostic_metrics), figsize=(5 * len(diagnostic_metrics), 3.8)
    )
    debris = debris_df["Metadata_cqc_debris"]
    for ax, metric in zip(np.atleast_1d(axes), diagnostic_metrics):
        x = debris_df[metric]
        bins = np.linspace(x.min(), x.max(), 60)
        ax.hist(
            [x[~debris], x[debris]],
            bins=bins,
            stacked=True,
            color=["lightgrey", "tab:red"],
            label=["kept", "debris"],
        )
        for row_index, example in examples_df.iterrows():
            ax.axvline(
                x[row_index],
                color=EXAMPLE_COLORS[example["group"]],
                alpha=0.5,
                linewidth=0.8,
            )
        label_metric_axis(ax, metric, "x")
        ax.set_ylabel("Number of cells (log scale)", fontsize=9)
        ax.set_yscale("log")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle(
        "Metrics that are not cutoffs: grey = kept, red = removed as debris by the cutoffs",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "diagnostic_metrics.png", dpi=150)
    plt.show()


# ### UMAPs coloured by QC result
# Two embeddings:
# 1. **Morphology**: every handcrafted feature (standardized, no PCA).
#    It shows where debris sits among the real morphologies.
# 2. **CQC metrics**: the `Metadata_CQC_*` metrics only (standardized).
#
# For each embedding, the first panel is passed vs failed, and the next panels show each condition on its own.
# The example cells are marked by tag.

# In[31]:


feature_columns = [
    col
    for col in sc_df.columns
    if not col.startswith("Metadata") and pd.api.types.is_numeric_dtype(sc_df[col])
]
morph = sc_df[feature_columns].replace([np.inf, -np.inf], np.nan)
morph = morph.loc[:, morph.isna().mean() < 0.05]
morph = morph.fillna(morph.median())
morph = morph.loc[:, morph.std() > 0]
print(f"Morphology UMAP on {morph.shape[1]} features")

umap_embeddings = {
    "morphology": umap.UMAP(random_state=RANDOM_STATE).fit_transform(
        StandardScaler().fit_transform(morph)
    ),
    "cqc_metrics": umap.UMAP(random_state=RANDOM_STATE).fit_transform(
        StandardScaler().fit_transform(cqc_metrics_df)
    ),
}


# In[32]:


for name, embedding in umap_embeddings.items():
    if in_notebook:
        plot_umap(embedding, name)
        plt.show()


# ### Crops: failed vs passed

# In[33]:


if in_notebook:
    plot_crop_montage(
        debris_df.loc[debris_df["Metadata_cqc_debris"]],
        "QC FAILED (debris)",
        save_name="qc_failed",
    )
    plt.show()
    plot_crop_montage(
        debris_df.loc[~debris_df["Metadata_cqc_debris"]],
        "QC PASSED (kept)",
        save_name="qc_passed",
    )
    plt.show()


# #### Crops: failed by each condition
# Use these to tune each cutoff. If a condition's crops show real cells, make its z-score more negative.

# In[34]:


for (name, condition), flag_col in zip(
    DEBRIS_CONDITIONS.items(), condition_flag_columns
):
    metric, z = next(iter(condition.items()))
    if in_notebook:
        plot_crop_montage(
            debris_df.loc[debris_df[flag_col]],
            f"{name}: {SHORT[metric]} z < {z}",
            info_columns=(metric, "Metadata_CQC_DebrisMarginZ"),
            save_name=f"failed_{name}",
        )
        plt.show()


# #### Crops: borderline cells
# The 12 cells closest to a cutoff, on either side. Wrong calls here show which way to move the cutoffs.

# In[35]:


borderline = debris_df.loc[margin.abs().nsmallest(N_CROPS).index].sort_values(
    "Metadata_CQC_DebrisMarginZ"
)
if in_notebook:
    plot_crop_montage(
        borderline,
        "Borderline cells (closest to a cutoff)",
        sample=False,
        save_name="borderline",
    )
    plt.show()


# ### Optional: 3D view of the example cells
# Set `SHOW_DEBRIS_3D_VIEWS = True` in an interactive session and forward port 8687.
# Shows the DNA channel with the **cell** mask overlaid.

# In[36]:


if in_notebook and SHOW_DEBRIS_3D_VIEWS:
    show_3d_views(
        example_cells,
        ["example_tag", "Metadata_CQC_DebrisMarginZ"],
        compartment="Cell",
    )


# ### Save (optional)
# Writes the single-cell profiles with the `Metadata_CQC_*` metrics and every part 2 flag
# to a separate exploration parquet. `sc_flagged_outliers.parquet` has the flags but not the metrics.

# In[37]:


if SAVE_DEBRIS_PROFILES:
    debris_df.drop(columns=["example_tag"]).to_parquet(debris_output_path, index=False)
    print(f"Wrote {debris_output_path.name}")
