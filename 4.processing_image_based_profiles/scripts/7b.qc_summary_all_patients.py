#!/usr/bin/env python
# coding: utf-8

# # 7b. QC summary across patients
#
# ## Purpose
# 1. Show how many single cells pass 7a QC, by **patient**, by **treatment**, and by **patient + treatment**,
#    and which QC filter removes the cells of each patient.
# 2. Run a UMAP on the **full feature set** (all features, standardized; **no PCA**) of every patient pooled,
#    coloured by patient and by QC result.
# 3. Run a second UMAP on the cells that **pass QC** only, coloured by patient, treatment, tumor type and plate.
# 4. Show image crops of cells that **pass** and **fail** QC, spread across patients and treatments.
#
# A cell **fails QC** when any of the seven filters of 7a flags it: missing values, small nucleus, large nucleus, high mass
# displacement, debris, no nucleus / low nucleus contrast, or two or more speckly channels. Step 8 removes the same cells: both read the list in `image_analysis_3D/file_utils/qc_flags.py`.
# No filter uses the organoid masks.
#
# The features are the 7a profiles before normalization, so differences between patients in the UMAP include batch effects.
#
# ## Inputs
# - `data/{patient}/image_based_profiles/4.qc_profiles/sc_flagged_outliers.parquet` for every patient
# - `data/{patient}/zstack_images/` and `data/{patient}/segmentation_masks/` (for the crops)
#
# ## Outputs
# - `4.processing_image_based_profiles/figures/qc_summary/*.png`
# - `4.processing_image_based_profiles/data/crop_cache/{patient}/*.npz`: crop cache, shared with 7a (ignored by git)
# - `4.processing_image_based_profiles/data/embeddings/umap_{all,passed}_cells.parquet`: the UMAP coordinates. They are loaded on the next run,
#   and fitted again only when the cells or features change
# - `4.processing_image_based_profiles/data/qc_summary/qc_counts_patient_treatment.csv`
# - `4.processing_image_based_profiles/data/qc_summary/qc_counts_patient_filter.csv`
#

# In[1]:


import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from image_analysis_3D.file_utils.embedding_cache import cached_umap
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from image_analysis_3D.file_utils.qc_flags import QC_FILTERS, check_qc_flags
from image_analysis_3D.visualization_utils import crop_utils

root_dir, in_notebook = init_notebook()

profile_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot/NF1_organoid_data")).resolve(),
    root_dir,
)


# In[2]:


image_based_profiles_subparent_name = "image_based_profiles"
# NF0037_T1_CQ1 is NF0037_T1 imaged again on another microscope; it would count the same organoids twice
EXCLUDE_PATIENTS = ["NF0037_T1_CQ1"]
RANDOM_STATE = 0

figure_dir = root_dir / "4.processing_image_based_profiles" / "figures" / "qc_summary"
figure_dir.mkdir(parents=True, exist_ok=True)
table_dir = root_dir / "4.processing_image_based_profiles" / "data" / "qc_summary"
table_dir.mkdir(parents=True, exist_ok=True)
# the crop QC app uses the same files
embedding_dir = root_dir / "4.processing_image_based_profiles" / "data" / "embeddings"
CELL_ID_COLUMNS = [
    "Metadata_patient",
    "Metadata_Experiment_WellFOV",
    "Metadata_Object_ObjectID",
]

profile_paths = {
    path.parents[2].name: path
    for path in sorted(
        (profile_base_dir / "data").glob(
            f"*/{image_based_profiles_subparent_name}/4.qc_profiles/sc_flagged_outliers.parquet"
        )
    )
    if path.parents[2].name not in EXCLUDE_PATIENTS
}
print(f"{len(profile_paths)} patients: {list(profile_paths)}")


# ## Load every patient
# Only the columns that all patients share are kept (NF0016_T1 has extra features).
#
# **Rows with no treatment annotation are dropped**, so they are in none of the figures or tables. They are empty rows with no
# well-FOV and no valid object ID. Step 8 removes them too (`Metadata_cqc_nan_detected`). The cell below prints how many there
# are, and warns if one of them has a well-FOV, because that is a real cell whose well has no match in the platemap.
#
# The NF0018_T6 FOV in the folder `E-3` is assumed to be `E5-3` (Fimepinostat). Step 6 makes this correction.

# In[3]:


common_columns = None
for patient, path in profile_paths.items():
    names = pq.read_schema(path).names
    check_qc_flags(names, f"{patient} {path.name}")
    common_columns = (
        names
        if common_columns is None
        else [c for c in common_columns if c in set(names)]
    )
common_columns = [c for c in common_columns if not c.startswith("__")]

sc_df = pd.concat(
    [
        pq.read_table(path, columns=common_columns)
        .to_pandas()
        .assign(Metadata_patient=patient)
        for patient, path in profile_paths.items()
    ],
    ignore_index=True,
)
# rows with no metadata are not cells (see the note above)
no_metadata = sc_df["Metadata_Experiment_Treatment"].isna()
print(f"Dropped {no_metadata.sum()} of {len(sc_df)} rows with no metadata")
unmatched_wells = sc_df.loc[
    no_metadata & sc_df["Metadata_Experiment_WellFOV"].notna(),
    ["Metadata_patient", "Metadata_Experiment_WellFOV"],
]
if len(unmatched_wells):
    print(
        f"WARNING: {len(unmatched_wells)} of them have a well-FOV but no treatment:\n"
        f"{unmatched_wells.value_counts()}"
    )
sc_df = sc_df.loc[~no_metadata].reset_index(drop=True)

qc_flag_columns = list(QC_FILTERS)
sc_df[qc_flag_columns] = sc_df[qc_flag_columns].fillna(False).astype(bool)
sc_df["Metadata_qc_passed"] = ~sc_df[qc_flag_columns].any(axis=1)
# one result per cell, so the parts add up to the total: the filter that removed it,
# or "more than one filter"
n_filters = sc_df[qc_flag_columns].sum(axis=1)
sc_df["Metadata_qc_result"] = np.select(
    [n_filters == 0, n_filters > 1],
    ["passed", "more than one filter"],
    default=sc_df[qc_flag_columns].idxmax(axis=1).map(QC_FILTERS),
)
print(sc_df.shape)
print(f"QC flags: {qc_flag_columns}")
sc_df[qc_flag_columns + ["Metadata_qc_passed"]].sum()


# ## Distribution of QC'd cells

# In[4]:


def qc_counts(group_columns):
    counts = (
        sc_df.groupby(group_columns)["Metadata_qc_passed"]
        .agg(passed="sum", total="size")
        .assign(failed=lambda d: d["total"] - d["passed"])
    )
    counts["percent_passed"] = 100 * counts["passed"] / counts["total"]
    return counts


def plot_qc_bars(counts, title, save_name):
    counts = counts.sort_values("passed", ascending=False)
    labels = [
        " | ".join(map(str, i)) if isinstance(i, tuple) else str(i)
        for i in counts.index
    ]
    fig, (ax_count, ax_pct) = plt.subplots(
        2, 1, figsize=(max(8, 0.35 * len(counts)), 7), sharex=True
    )
    positions = np.arange(len(counts))
    ax_count.bar(positions, counts["passed"], color="tab:blue", label="passed")
    ax_count.bar(
        positions,
        counts["failed"],
        bottom=counts["passed"],
        color="tab:red",
        label="failed",
    )
    ax_count.set_ylabel("Cells")
    ax_count.legend()
    ax_count.set_title(title)
    ax_pct.bar(positions, counts["percent_passed"], color="tab:blue")
    ax_pct.set_ylabel("% passed")
    ax_pct.set_ylim(0, 100)
    ax_pct.set_xticks(positions)
    ax_pct.set_xticklabels(labels, rotation=90)
    fig.tight_layout()
    fig.savefig(figure_dir / f"{save_name}.png", dpi=150, bbox_inches="tight")
    return fig


# colour follows the filter; blue = passed, as in the other figures
QC_RESULT_COLORS = {
    "passed": "#1f77b4",
    "debris": "#b01e5b",
    "small nucleus": "#f47230",
    "large nucleus": "#00b894",
    "high mass displacement": "#f2a600",
    "no / low-contrast nucleus": "#7f7f7f",
    "speckly channels": "#8c564b",
    "more than one filter": "#6a4ce2",
    "missing values": "#ee7fac",
}
# dark segments that need white numbers
LIGHT_TEXT_RESULTS = ("passed", "debris", "more than one filter", "speckly channels")


def plot_qc_breakdown(counts, title, save_name, min_label_percent=4):
    """Stacked bars of the QC result: cells (top) and percent of the group's cells (bottom)."""
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    percent = 100 * counts.div(counts.sum(axis=1), axis=0)
    positions = np.arange(len(counts))
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    for ax, table, ylabel in (
        (axes[0], counts, "Cells"),
        (axes[1], percent, "% of the patient's cells"),
    ):
        bottom = np.zeros(len(table))
        for result, color in QC_RESULT_COLORS.items():
            values = table[result].to_numpy(dtype=float)
            if not values.any():  # no empty results in the legend
                continue
            ax.bar(
                positions,
                values,
                bottom=bottom,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                width=0.75,
                label=result,
            )
            if table is percent:
                for x, value, base in zip(positions, values, bottom):
                    if value >= min_label_percent:
                        ax.text(
                            x,
                            base + value / 2,
                            f"{value:.0f}",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color="white" if result in LIGHT_TEXT_RESULTS else "black",
                        )
            bottom += values
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(counts.index, rotation=45, ha="right")
    axes[0].set_title(title, loc="left")
    axes[0].legend(title="QC result", frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(figure_dir / f"{save_name}.png", dpi=150, bbox_inches="tight")
    return fig


# ### By patient, and which filter removes the cells
# Each cell is counted once: it passed, one filter removed it, or more than one filter flagged it.
# The table below the figure gives the total for each filter, where a cell flagged by two filters counts in both.

# In[ ]:


filter_counts = (
    pd.crosstab(sc_df["Metadata_patient"], sc_df["Metadata_qc_result"])
    .reindex(columns=list(QC_RESULT_COLORS), fill_value=0)
    .rename_axis(columns=None)
)
filter_counts.to_csv(table_dir / "qc_counts_patient_filter.csv")
if in_notebook:
    plot_qc_breakdown(
        filter_counts,
        "QC'd cells by patient and by the filter that removes them",
        "qc_by_patient",
    )
    plt.show()
sc_df.groupby("Metadata_patient")[qc_flag_columns].sum().rename(
    columns=QC_FILTERS
).join(qc_counts(["Metadata_patient"]))


# ### By treatment (all patients pooled)

# In[ ]:


treatment_counts = qc_counts(["Metadata_Experiment_Treatment"])

if in_notebook:
    plot_qc_bars(treatment_counts, "QC'd cells by treatment", "qc_by_treatment")
    plt.show()
treatment_counts


# ### By patient + treatment
# Left: cells that pass QC. Right: percent of cells that pass QC. An empty cell means that patient has no cells for that treatment.
# NF0016_T1 has no Staurosporine cells because there are no images for its Staurosporine wells (C2, C11, G2, G11).

# In[ ]:


patient_treatment_counts = qc_counts(
    ["Metadata_patient", "Metadata_Experiment_Treatment"]
)
patient_treatment_counts.to_csv(table_dir / "qc_counts_patient_treatment.csv")

treatment_order = treatment_counts.sort_values("passed", ascending=False).index
passed_matrix = patient_treatment_counts["passed"].unstack()[treatment_order]
percent_matrix = patient_treatment_counts["percent_passed"].unstack()[treatment_order]
if in_notebook:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(2 * 0.55 * len(treatment_order) + 4, 0.5 * len(passed_matrix) + 2.5),
    )
    for ax, matrix, cmap, label, fmt in [
        (axes[0], passed_matrix, "viridis", "Cells passed", "{:.0f}"),
        (axes[1], percent_matrix, "RdYlBu", "% passed", "{:.0f}"),
    ]:
        image = ax.imshow(
            matrix.to_numpy(dtype=float),
            cmap=cmap,
            aspect="auto",
            vmin=0 if label == "% passed" else None,
            vmax=100 if label == "% passed" else None,
        )
        ax.set_xticks(range(matrix.shape[1]))
        ax.set_xticklabels(matrix.columns, rotation=90)
        ax.set_yticks(range(matrix.shape[0]))
        ax.set_yticklabels(matrix.index)
        for (row, col), value in np.ndenumerate(matrix.to_numpy(dtype=float)):
            if not np.isnan(value):
                rgba = image.cmap(image.norm(value))
                text_color = (
                    "black"
                    if 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] > 0.5
                    else "white"
                )
                ax.text(
                    col,
                    row,
                    fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color=text_color,
                )
        fig.colorbar(image, ax=ax, label=label, shrink=0.8)
        ax.set_title(label)
    fig.suptitle("QC'd cells by patient + treatment")
    fig.tight_layout()
    fig.savefig(
        figure_dir / "qc_by_patient_treatment.png", dpi=150, bbox_inches="tight"
    )
    plt.show()


# ## UMAP on the full feature set
# All numeric non-`Metadata` columns, standardized. No PCA.
# Features with more than 5% missing values are dropped, other missing values take the median, and constant features are dropped.
# Every cell is embedded (passed and failed).

# In[8]:


feature_columns = [
    col
    for col in sc_df.columns
    if not col.startswith("Metadata") and pd.api.types.is_numeric_dtype(sc_df[col])
]
features = sc_df[feature_columns].replace([np.inf, -np.inf], np.nan)
features = features.loc[:, features.isna().mean() < 0.05]
features = features.fillna(features.median())
features = features.loc[:, features.std() > 0]
print(f"UMAP on {features.shape[0]} cells x {features.shape[1]} features")

sc_df[["UMAP1", "UMAP2"]] = cached_umap(
    features,
    sc_df[CELL_ID_COLUMNS],
    embedding_dir / "umap_all_cells.parquet",
    random_state=RANDOM_STATE,
)


# In[ ]:


def as_labels(values):
    """Category labels as plain strings; missing values become "missing" (astype(str) keeps NaN as NaN)."""
    values = pd.Series(values)
    return values.astype(object).where(values.notna(), "missing").astype(str)


def category_colors(values):
    categories = sorted(as_labels(values).unique())
    tab20 = plt.get_cmap("tab20").colors
    palette = list(tab20[0::2] + tab20[1::2]) + list(plt.get_cmap("tab20b").colors)
    return dict(zip(categories, palette))


def plot_categorical(ax, df, column, x="UMAP1", y="UMAP2", title=None):
    """One scatter call in shuffled order, so no category is drawn on top of the others."""
    df = df.sample(frac=1, random_state=RANDOM_STATE)
    colors = category_colors(df[column])
    ax.scatter(
        df[x],
        df[y],
        s=2,
        alpha=0.5,
        rasterized=True,
        c=as_labels(df[column]).map(colors).tolist(),
    )
    for category, color in colors.items():
        ax.scatter([], [], s=20, color=color, label=category)
    ax.legend(
        fontsize=7,
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        ncol=1 if len(colors) <= 16 else 2,
    )
    ax.set_title(title or column.removeprefix("Metadata_"))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")


patients = sorted(sc_df["Metadata_patient"].unique())
patient_colors = category_colors(patients)
shuffled = sc_df.sample(frac=1, random_state=RANDOM_STATE)
if in_notebook:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    plot_categorical(axes[0], sc_df, "Metadata_patient", title="Coloured by patient")

    # one scatter call in shuffled order, so neither group is drawn on top of the other
    passed = shuffled["Metadata_qc_passed"]
    axes[1].scatter(
        shuffled["UMAP1"],
        shuffled["UMAP2"],
        s=2,
        alpha=0.5,
        rasterized=True,
        c=np.where(passed, "tab:blue", "tab:red"),
    )
    for color, label in [
        ("tab:blue", f"passed ({int(passed.sum())})"),
        ("tab:red", f"failed ({int((~passed).sum())})"),
    ]:
        axes[1].scatter([], [], s=20, color=color, label=label)
    axes[1].legend()
    axes[1].set_title("Coloured by QC result")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.suptitle(
        f"UMAP of all patients, full feature set ({features.shape[1]} features, no PCA)"
    )
    fig.tight_layout()
    fig.savefig(
        figure_dir / "umap_full_features_by_patient.png", dpi=150, bbox_inches="tight"
    )
    plt.show()


# One panel per patient: that patient's cells in blue (passed QC) or red (failed QC); all other patients in grey.

# In[ ]:


n_columns = 4
n_rows = int(np.ceil(len(patients) / n_columns))
if in_notebook:
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(4 * n_columns, 4 * n_rows))
    for ax, patient in zip(axes.flat, patients):
        own = sc_df["Metadata_patient"] == patient
        ax.scatter(
            sc_df.loc[~own, "UMAP1"],
            sc_df.loc[~own, "UMAP2"],
            s=1,
            color="lightgrey",
            alpha=0.3,
            rasterized=True,
        )
        # one scatter call in shuffled order, so neither group is drawn on top of the other
        subset = sc_df.loc[own].sample(frac=1, random_state=RANDOM_STATE)
        ax.scatter(
            subset["UMAP1"],
            subset["UMAP2"],
            s=2,
            alpha=0.6,
            rasterized=True,
            c=np.where(subset["Metadata_qc_passed"], "tab:blue", "tab:red"),
        )
        n_passed = int(subset["Metadata_qc_passed"].sum())
        ax.set_title(
            f"{patient}: {n_passed} of {len(subset)} passed ({n_passed / len(subset):.0%})",
            fontsize=9,
        )
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.legend(
        handles=[
            plt.Line2D(
                [], [], marker="o", linestyle="", color="tab:blue", label="passed QC"
            ),
            plt.Line2D(
                [], [], marker="o", linestyle="", color="tab:red", label="failed QC"
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color="lightgrey",
                label="other patients",
            ),
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(
        figure_dir / "umap_full_features_per_patient.png", dpi=150, bbox_inches="tight"
    )
    plt.show()


# ## UMAP of the cells that pass QC
# A new UMAP fitted on the passing cells only (same feature processing, no PCA), so the failed cells do not shape the embedding.

# In[11]:


passed_df = sc_df.loc[sc_df["Metadata_qc_passed"]].reset_index(drop=True)
passed_features = passed_df[feature_columns].replace([np.inf, -np.inf], np.nan)
passed_features = passed_features.loc[:, passed_features.isna().mean() < 0.05]
passed_features = passed_features.fillna(passed_features.median())
passed_features = passed_features.loc[:, passed_features.std() > 0]
print(
    f"UMAP on {passed_features.shape[0]} passing cells x {passed_features.shape[1]} features"
)

passed_df[["UMAP1", "UMAP2"]] = cached_umap(
    passed_features,
    passed_df[CELL_ID_COLUMNS],
    embedding_dir / "umap_passed_cells.parquet",
    random_state=RANDOM_STATE,
)


# In[ ]:


color_columns = {
    "Metadata_patient": "Patient",
    "Metadata_Experiment_Treatment": "Treatment",
    "Metadata_Biology_TumorType": "Tumor type",
    "Metadata_Experiment_PlateID": "Plate",
}
if in_notebook:
    fig, axes = plt.subplots(2, 2, figsize=(17, 13))
    for ax, (column, title) in zip(axes.flat, color_columns.items()):
        plot_categorical(ax, passed_df, column, title=title)
    fig.suptitle(
        f"UMAP of cells that pass QC ({len(passed_df)} cells, {passed_features.shape[1]} features, no PCA)"
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "umap_passed_cells.png", dpi=150, bbox_inches="tight")
    plt.show()


# In[ ]:


n_columns = 4
n_rows = int(np.ceil(len(patients) / n_columns))
if in_notebook:
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(4 * n_columns, 4 * n_rows))
    for ax, patient in zip(axes.flat, patients):
        own = passed_df["Metadata_patient"] == patient
        ax.scatter(
            passed_df.loc[~own, "UMAP1"],
            passed_df.loc[~own, "UMAP2"],
            s=1,
            color="lightgrey",
            alpha=0.3,
            rasterized=True,
        )
        ax.scatter(
            passed_df.loc[own, "UMAP1"],
            passed_df.loc[own, "UMAP2"],
            s=2,
            alpha=0.6,
            color="tab:blue",
            rasterized=True,
        )
        ax.set_title(f"{patient} ({int(own.sum())} passing cells)", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Cells that pass QC: each panel's patient in blue, all other patients in grey",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(
        figure_dir / "umap_passed_cells_per_patient.png", dpi=150, bbox_inches="tight"
    )
    plt.show()


# ## Crops of cells that pass and fail QC
# Cells are spread across patients and treatments: one random cell per patient + treatment pair,
# then taken in turn from each patient, so every patient shows up and the treatments differ.
#
# Each crop is a max projection over z: DNA in grey, AGP in magenta, the cell outline in yellow and the
# nucleus outline in red. Titles give the patient, the treatment, the well-FOV and object ID, and for
# failed cells the QC flags that removed them. Crops are cached per patient in
# `4.processing_image_based_profiles/data/crop_cache/` (shared with 7a), so only the first run reads the TIFFs.

# In[14]:


N_MONTAGE_CELLS = 24
# in the repository (ignored by git), not on the mount: shared with 7a
crop_cache_root = root_dir / "4.processing_image_based_profiles" / "data" / "crop_cache"
MONTAGE_COLUMNS = 6
location_columns = [
    f"Metadata_Location_{compartment}_{bound}{axis}"
    for compartment in ("Cell", "Nuclei")
    for bound in ("Min", "Max")
    for axis in "XYZ"
]


def pick_spread(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """One random cell per patient + treatment, then taken in turn from each patient."""
    one_per_group = (
        df.dropna(subset=location_columns + ["Metadata_Object_ObjectID"])
        .sample(frac=1, random_state=RANDOM_STATE)
        .drop_duplicates(["Metadata_patient", "Metadata_Experiment_Treatment"])
    )
    turn = one_per_group.groupby("Metadata_patient").cumcount()
    return (
        one_per_group.assign(_turn=turn)
        .sort_values(["_turn", "Metadata_patient"])
        .head(n)
        .drop(columns="_turn")
    )


def failed_flags(row: pd.Series) -> str:
    return ", ".join(
        col.removeprefix("Metadata_cqc_").removesuffix("_outlier").replace("_", " ")
        for col in qc_flag_columns
        if row[col]
    )


def plot_qc_montage(df: pd.DataFrame, title: str, save_name: str):
    n_rows = int(np.ceil(len(df) / MONTAGE_COLUMNS))
    fig, axes = plt.subplots(
        n_rows,
        MONTAGE_COLUMNS,
        figsize=(MONTAGE_COLUMNS * 3.2, n_rows * 3.7),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, df.iterrows()):
        patient_dir = profile_base_dir / "data" / row["Metadata_patient"]
        cache_dir = crop_cache_root / row["Metadata_patient"]
        crop_utils.draw_crop(
            ax, crop_utils.get_crop(patient_dir, row, cache_dir=cache_dir)
        )
        lines = [
            f"{row['Metadata_patient']} | {row['Metadata_Experiment_Treatment']}",
            f"{row['Metadata_Experiment_WellFOV']} #{int(row['Metadata_Object_ObjectID'])}",
        ]
        if not row["Metadata_qc_passed"]:
            lines.append(f"failed: {failed_flags(row)}")
        ax.set_title("\n".join(lines), fontsize=7, loc="left")
    fig.suptitle(
        f"{title} ({len(df)} cells from {df['Metadata_patient'].nunique()} patients, "
        f"{df['Metadata_Experiment_Treatment'].nunique()} treatments)\n"
        "DNA grey, AGP magenta; cell outline yellow, nucleus outline red",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(figure_dir / f"{save_name}.png", dpi=150, bbox_inches="tight")
    return fig


# In[15]:


if in_notebook:
    passed_cells = pick_spread(sc_df.loc[sc_df["Metadata_qc_passed"]], N_MONTAGE_CELLS)
    plot_qc_montage(passed_cells, "Cells that PASS QC", "montage_qc_passed")
    plt.show()


# In[16]:


if in_notebook:
    failed_cells = pick_spread(sc_df.loc[~sc_df["Metadata_qc_passed"]], N_MONTAGE_CELLS)
    plot_qc_montage(failed_cells, "Cells that FAIL QC", "montage_qc_failed")
    plt.show()
