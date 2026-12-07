#!/usr/bin/env python
# coding: utf-8

# # 7c. Debris filter (exploration)
#
# ## Purpose
# Flag **debris**: segmented "cells" that lack a nucleus, or that appear to lack one.
#
# 1. Nucleus-presence metrics are computed per cell and stored as **`Metadata_CQC_*`** columns.
# 2. **cosmicqc** (`label_outliers`) flags cells whose metrics fall past a z-score cutoff. The result is a
#    **CytoDataFrame** with one `Metadata_cqc_debris_<condition>_is_outlier` column per condition,
#    and `Metadata_cqc_debris` set when any condition fires.
# 3. The cutoffs are checked visually:
#    - every metric plotted against every other metric, with the keep/remove cutoff on each axis
#    - UMAPs (all morphology features, and CQC-metric space) coloured by QC passed/failed
#    - image crops of failed and passed cells, and of really good, borderline and really bad cells.
#      These example cells are marked by name on **every** UMAP and metric plot.
#
# Only rule-based cutoffs are used, with no machine-learning models: a fixed z-score rule is easier to
# check and to apply the same way across batches.
#
# This is an **exploration** notebook. It is not yet in the pipeline and it does not change
# `sc_flagged_outliers.parquet`. Set `SAVE_OUTPUT = True` to write the flagged profiles to a separate parquet.
#
# ## Metrics (`Metadata_CQC_*`)
# Cells and nuclei share an object ID, so a missing nucleus shows up as a mismatch between a cell and its own nucleus.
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
#
# ## Inputs
# - `data/{patient}/image_based_profiles/4.qc_profiles/sc_flagged_outliers.parquet` (output of 7b)
# - `data/{patient}/segmentation_masks/{well_fov}/{cell,nuclei}_mask.tiff`
# - `data/{patient}/zstack_images/{well_fov}/{well_fov}_{405,555}.tif` (DNA, AGP)
#
# ## Outputs
# - `4.qc_profiles/sc_debris_mask_features.parquet`: cache of the mask-based metrics
# - `4.qc_profiles/debris_crop_cache/*.npz`: cache of the 2D crops shown in the montages (delete the folder, or set `REBUILD_CROP_CACHE = True`, after the images or masks change)
# - `4.qc_profiles/sc_debris_flagged_exploration.parquet`: only when `SAVE_OUTPUT = True`
# - `4.processing_image_based_profiles/figures/debris_filter/{patient}/*.png`

# In[ ]:


import os
import pathlib
import tempfile
from functools import lru_cache

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import tifffile
import umap
from cosmicqc import label_outliers
from cytodataframe import CytoDataFrame
from image_analysis_3D.file_utils.arg_parsing_utils import parse_args
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from sklearn.preprocessing import StandardScaler

root_dir, in_notebook = init_notebook()

profile_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot/NF1_organoid_data")).resolve(),
    root_dir,
)

# In[ ]:


if not in_notebook:
    args = parse_args()
    patient = args["patient"]
    image_based_profiles_subparent_name = args["image_based_profiles_subparent_name"]
else:
    patient = "NF0014_T1"
    image_based_profiles_subparent_name = "image_based_profiles"

# Write the flagged profiles only when you are happy with the cutoffs
SAVE_OUTPUT = False
# Crop montages are 3 rows x 4 columns
N_CROPS = 12
CROP_COLUMNS = 4
# Interactive 3D CytoDataFrame views need a forwarded port (8688), so they are off for headless runs
SHOW_3D_VIEWS = False
RANDOM_STATE = 0
# Re-read every crop from the TIFFs and overwrite the crop cache
REBUILD_CROP_CACHE = False

# ## Paths

# In[ ]:


patient_dir = profile_base_dir / "data" / patient
qc_dir = patient_dir / image_based_profiles_subparent_name / "4.qc_profiles"

sc_qc_path = (qc_dir / "sc_flagged_outliers.parquet").resolve(strict=True)
mask_feature_cache_path = qc_dir / "sc_debris_mask_features.parquet"
debris_output_path = qc_dir / "sc_debris_flagged_exploration.parquet"
crop_cache_dir = qc_dir / "debris_crop_cache"
crop_cache_dir.mkdir(parents=True, exist_ok=True)

figure_dir = (
    root_dir
    / "4.processing_image_based_profiles"
    / "figures"
    / "debris_filter"
    / patient
)
figure_dir.mkdir(parents=True, exist_ok=True)

OBJECT_KEYS = ["Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID"]

# ## Load the single-cell profiles (after 7b QC)
# Cells with NaN in the key columns (`Metadata_cqc_nan_detected`) cannot be scored and are left out.

# In[ ]:


sc_df = pd.read_parquet(sc_qc_path)
sc_df = sc_df.loc[~sc_df["Metadata_cqc_nan_detected"]].reset_index(drop=True)
print(sc_df.shape)

resolution_um = {
    axis: float(sc_df[f"Metadata_Microscopy_{axis}ResolutionUm"].iloc[0])
    for axis in "XYZ"
}
print(f"Voxel size (um): {resolution_um}")

prior_qc_columns = [
    col
    for col in sc_df.columns
    if col.startswith("Metadata_cqc") and col != "Metadata_cqc_nan_detected"
]
sc_df[prior_qc_columns].sum()

# ## Image and mask access
# The images and masks are uncompressed TIFFs, so they are memory-mapped and only the crop
# around each object is read from disk.

# In[ ]:


CHANNEL_CODES = {"DNA": "405", "AGP": "555"}


def fov_dir_name(well_fov: str) -> str:
    # metadata stores well-FOV as e.g. C10_1, directories on disk use C10-1
    return well_fov.replace("_", "-")


@lru_cache(maxsize=32)
def open_volume(path: str) -> np.ndarray:
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        # compressed or non-contiguous TIFF: fall back to a full read
        return tifffile.imread(path)


def volume_path(well_fov: str, kind: str) -> str:
    fov = fov_dir_name(well_fov)
    if kind in CHANNEL_CODES:
        return str(
            patient_dir / "zstack_images" / fov / f"{fov}_{CHANNEL_CODES[kind]}.tif"
        )
    return str(patient_dir / "segmentation_masks" / fov / f"{kind}_mask.tiff")


def object_bbox(row: pd.Series, pad_xy: int = 0, shape=None) -> tuple:
    # union of the cell and nucleus bounding boxes, so a nucleus outside its cell is still in view
    bounds = []
    for axis, pad in (("Z", 0), ("Y", pad_xy), ("X", pad_xy)):
        lo = min(
            row[f"Metadata_Location_Cell_Min{axis}"],
            row[f"Metadata_Location_Nuclei_Min{axis}"],
        )
        hi = max(
            row[f"Metadata_Location_Cell_Max{axis}"],
            row[f"Metadata_Location_Nuclei_Max{axis}"],
        )
        bounds.append((int(lo) - pad, int(hi) + 1 + pad))
    if shape is not None:
        bounds = [(max(lo, 0), min(hi, dim)) for (lo, hi), dim in zip(bounds, shape)]
    return tuple(slice(lo, hi) for lo, hi in bounds)


# ## Compute the `Metadata_CQC_*` metrics
# ### Mask-based metrics
# Measured on each cell's own label in the cell and nuclei masks. The first run reads every FOV's masks
# (several minutes over the mount). The result is cached.

# In[ ]:


def mask_features_for_fov(fov_df: pd.DataFrame) -> pd.DataFrame:
    well_fov = fov_df["Metadata_Experiment_WellFOV"].iloc[0]
    cell_mask = open_volume(volume_path(well_fov, "cell"))
    nuc_mask = open_volume(volume_path(well_fov, "nuclei"))
    records = []
    for _, row in fov_df.iterrows():
        oid = row["Metadata_Object_ObjectID"]
        bbox = object_bbox(row, pad_xy=1, shape=cell_mask.shape)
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


if mask_feature_cache_path.exists():
    mask_features_df = pd.read_parquet(mask_feature_cache_path)
    print(f"Loaded cached mask metrics from {mask_feature_cache_path}")
else:
    fov_groups = list(sc_df.groupby("Metadata_Experiment_WellFOV"))
    frames = []
    for i, (_, fov_df) in enumerate(fov_groups, start=1):
        frames.append(mask_features_for_fov(fov_df))
        if i % 10 == 0 or i == len(fov_groups):
            print(f"{i}/{len(fov_groups)} FOVs done")
    mask_features_df = pd.concat(frames, ignore_index=True)
    mask_features_df.to_parquet(mask_feature_cache_path, index=False)

mask_features_aligned = sc_df[OBJECT_KEYS].merge(
    mask_features_df, on=OBJECT_KEYS, how="left"
)
assert len(mask_features_aligned) == len(sc_df)

# ### All metrics
# Skewed ratios are log10-transformed, because cosmicqc cuts on z-scores, and z-scores of a heavily
# skewed ratio put the cutoff in the wrong place.

# In[ ]:


def safe_log10(values: pd.Series) -> pd.Series:
    return np.log10(values.clip(lower=1e-4))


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


cqc_metrics_df.describe(percentiles=[0.01, 0.05, 0.5]).T

# ## Flag debris with cosmicqc
# Each condition is one metric with a z-score cutoff (negative = flag below the mean).
# A cell is debris when **any** condition fires.
#
# `label_outliers` drops every `Metadata_cqc_*` column of its input, so it runs on the object keys and the
# `Metadata_CQC_*` metrics only, and its result is merged back. The 7b flags are kept.

# In[ ]:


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

# In[ ]:


# The labelled result is a CytoDataFrame; its display options carry the cosmicqc cutoffs
print(type(debris_cdf).__name__, debris_cdf._custom_attrs.get("display_options"))

# In[ ]:


print("How many conditions fire per debris cell:")
print(
    debris_df.loc[debris_df["Metadata_cqc_debris"], condition_flag_columns]
    .sum(axis=1)
    .value_counts()
    .sort_index()
)
print("\nOverlap with the 7b flags (debris cells that also carry each flag):")
debris_df.loc[debris_df["Metadata_cqc_debris"], prior_qc_columns].sum()

# ## Example cells: really good, borderline, really bad
# Picked by `Metadata_CQC_DebrisMarginZ`, the distance of a cell's worst metric from its cutoff (in z units):
# - **G1-G4 (good)**: random picks from the top 10% (every metric well clear of its cutoff)
# - **M1-M4 (borderline)**: the two cells that pass closest to a cutoff and the two that fail closest to one
# - **B1-B4 (bad)**: random picks from the bottom 3%
#
# These 12 cells are marked by name on every UMAP and metric plot below.

# In[ ]:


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

# ## Crop montage helper
# One panel per cell: DNA in **grey/white**, AGP in **magenta**, maximum projection over the cell's z-range.
# Outlines: **yellow** = this cell's mask, **red** = this cell's own nucleus mask.
# A real cell has a bright DNA blob inside the red outline, and the red outline sits inside the yellow one.

# In[ ]:


def _normalize(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, (1, 99.5))
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def _read_crop(row: pd.Series, pad_xy: int) -> dict:
    """Read one object's crop from the TIFF volumes (slow: reads from the image server)."""
    well_fov, oid = row["Metadata_Experiment_WellFOV"], row["Metadata_Object_ObjectID"]
    dna_vol = open_volume(volume_path(well_fov, "DNA"))
    bbox = object_bbox(row, pad_xy=pad_xy, shape=dna_vol.shape)
    return {
        "dna": np.asarray(dna_vol[bbox]).max(axis=0),
        "agp": np.asarray(open_volume(volume_path(well_fov, "AGP"))[bbox]).max(axis=0),
        "cell": (
            np.asarray(open_volume(volume_path(well_fov, "cell"))[bbox]) == oid
        ).any(axis=0),
        "nuc": (
            np.asarray(open_volume(volume_path(well_fov, "nuclei"))[bbox]) == oid
        ).any(axis=0),
    }


_crop_memory_cache: dict = {}


def get_crop(row: pd.Series, pad_xy: int = 30) -> dict:
    """Crop for one object: from memory, then from the on-disk cache, then from the TIFFs."""
    key = (
        row["Metadata_Experiment_WellFOV"],
        int(row["Metadata_Object_ObjectID"]),
        pad_xy,
    )
    if key in _crop_memory_cache and not REBUILD_CROP_CACHE:
        return _crop_memory_cache[key]
    cache_path = crop_cache_dir / f"{key[0]}_obj{key[1]}_pad{pad_xy}.npz"
    if cache_path.exists() and not REBUILD_CROP_CACHE:
        with np.load(cache_path) as cached:
            crop = {name: cached[name] for name in cached.files}
    else:
        crop = _read_crop(row, pad_xy)
        np.savez_compressed(cache_path, **crop)
    _crop_memory_cache[key] = crop
    return crop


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
        crop = get_crop(row)
        dna, agp = _normalize(crop["dna"]), _normalize(crop["agp"])
        rgb = np.clip(np.stack([dna + 0.7 * agp, dna, dna + 0.7 * agp], axis=-1), 0, 1)
        ax.imshow(rgb)
        if crop["cell"].any():
            ax.contour(crop["cell"], levels=[0.5], colors="yellow", linewidths=0.9)
        if crop["nuc"].any():
            ax.contour(crop["nuc"], levels=[0.5], colors="red", linewidths=0.9)
        header = (
            f"{row['Metadata_Experiment_WellFOV']} #{row['Metadata_Object_ObjectID']}"
        )
        if tag_column is not None and pd.notna(row.get(tag_column)):
            header = f"[{row[tag_column]}] {header}"
        status = "DEBRIS" if row.get("Metadata_cqc_debris", False) else "kept"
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


# ### Crops of the example cells
# Rows: good (top), borderline (middle), bad (bottom). The frame colour matches the markers in the plots below.

# In[ ]:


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

# ## Every metric against every other metric
# - **Diagonal**: the distribution of the metric, kept (grey) and debris (red), with the cutoff (dashed).
# - **Below the diagonal**: one metric against another, with the cutoff of each axis's metric. The shaded
#   band is the region that metric removes.
# - The example cells are marked by tag (green = good, orange = borderline, black = bad).

# In[ ]:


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


plot_metric_pairs(RULE_METRICS, "metric_pairs_cutoff_metrics")
plt.show()

# ### Diagnostic metrics (no cutoff)
# How the metrics that are *not* cutoffs separate the debris that the cutoffs find.

# In[ ]:


diagnostic_metrics = [m for m in CQC_METRICS if m not in RULE_METRICS]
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

# ## UMAPs coloured by QC result
# Two embeddings:
# 1. **Morphology**: every handcrafted feature (standardized, no PCA).
#    It shows where debris sits among the real morphologies.
# 2. **CQC metrics**: the `Metadata_CQC_*` metrics only (standardized).
#
# For each embedding, the first panel is passed vs failed, and the next panels show each condition on its own.
# The example cells are marked by tag.

# In[16]:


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

# In[17]:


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


for name, embedding in umap_embeddings.items():
    plot_umap(embedding, name)
    plt.show()

# ## Crops: failed vs passed

# In[18]:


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

# ### Crops: failed by each condition
# Use these to tune each cutoff. If a condition's crops show real cells, make its z-score more negative.

# In[19]:


for (name, condition), flag_col in zip(
    DEBRIS_CONDITIONS.items(), condition_flag_columns
):
    metric, z = next(iter(condition.items()))
    plot_crop_montage(
        debris_df.loc[debris_df[flag_col]],
        f"{name}: {SHORT[metric]} z < {z}",
        info_columns=(metric, "Metadata_CQC_DebrisMarginZ"),
        save_name=f"failed_{name}",
    )
    plt.show()

# ### Crops: borderline cells
# The 12 cells closest to a cutoff, on either side. Wrong calls here show which way to move the cutoffs.

# In[20]:


borderline = debris_df.loc[margin.abs().nsmallest(N_CROPS).index].sort_values(
    "Metadata_CQC_DebrisMarginZ"
)
plot_crop_montage(
    borderline,
    "Borderline cells (closest to a cutoff)",
    sample=False,
    save_name="borderline",
)
plt.show()

# ## Optional: 3D CytoDataFrame view of the example cells
# Set `SHOW_3D_VIEWS = True` in an interactive session and forward port 8688
# (7a uses 8686 and 7b uses 8687). Shows the DNA channel with the **cell** mask overlaid.

# In[21]:


if SHOW_3D_VIEWS and in_notebook:
    import pyvista as pv
    from image_analysis_3D.visualization_utils.cytodataframe_utils import (
        CdfDataClass,
        add_label_overlay_and_scale_bar,
        make_voxel_view,
    )

    pv.global_theme.trame.jupyter_server_port = 8688
    if not hasattr(CytoDataFrame, "_orig_add_label_overlay_to_plotter"):
        CytoDataFrame._orig_add_label_overlay_to_plotter = (
            CytoDataFrame._add_label_overlay_to_plotter
        )
    CytoDataFrame._add_label_overlay_to_plotter = add_label_overlay_and_scale_bar

    mask_link_dir = (
        pathlib.Path(tempfile.gettempdir())
        / "cytodataframe_nf1_3d_mask_links"
        / patient
        / "Cell"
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
        mask_name="cell_mask.tiff",
        resolution_columns=[
            f"Metadata_Microscopy_{axis}ResolutionUm" for axis in "XYZ"
        ],
        bbox_column_map={
            f"{axis.lower()}_{bound.lower()}": f"Metadata_Location_Cell_{bound}{axis}"
            for axis in "XYZ"
            for bound in ("Min", "Max")
        },
        center_columns=[f"Metadata_Location_Cell_Center{axis}" for axis in "XYZ"],
    )
    display(
        make_voxel_view(
            example_cells,
            ["example_tag"]
            + OBJECT_KEYS
            + ["Metadata_CQC_DebrisMarginZ", "Image_FileName_DNA"],
            cdf_params,
        ).show_widget_table(column="Image_FileName_DNA", backend="server")
    )

# ## Save (optional)
# Writes the single-cell profiles with the `Metadata_CQC_*` metrics and every `Metadata_cqc_debris*` flag
# to a separate exploration parquet. `sc_flagged_outliers.parquet` is not changed.

# In[22]:


if SAVE_OUTPUT:
    debris_df.drop(columns=["example_tag"]).to_parquet(debris_output_path, index=False)
    print(f"Wrote {debris_output_path}")
else:
    print("SAVE_OUTPUT is False; nothing written")
