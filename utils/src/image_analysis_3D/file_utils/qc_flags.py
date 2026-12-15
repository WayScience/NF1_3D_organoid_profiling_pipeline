"""The single-cell QC flags that remove a cell.

Step 8 (normalization) drops the cells with any of these flags, and 7b (QC summary) counts them
as failed. Both read this list, so "passed" means the same cells in the figures and the profiles.
"""

from collections.abc import Iterable

import pandas as pd

# flag column: name in the figures. All of them are set in 7a.single_cell_qc.
QC_FILTERS = {
    "Metadata_cqc_small_nuclei_outlier": "small nucleus",
    "Metadata_cqc_large_nuclei_outlier": "large nucleus",
    "Metadata_cqc_mass_displacement_outlier": "high mass displacement",
    # any of the four debris conditions: nucleus outside the cell, dim nucleus,
    # tiny nucleus for the cell, little DNA in the nucleus
    "Metadata_cqc_debris": "debris",
    # no nucleus in the mask, or a nucleus barely brighter (DNA) than the background around it
    "Metadata_cqc_no_or_low_contrast_nucleus": "no / low-contrast nucleus",
    # two or more of DNA, ER, AGP and Mito are only noise in the cell
    "Metadata_cqc_speckly_channels": "speckly channels",
    "Metadata_cqc_nan_detected": "missing values",
}


# 7a sets each umbrella flag above from these part flags. The parts do not remove a cell by
# themselves: one speckly channel is kept (in SARCO219_T2 the DNA was speckly in 90% of cells).
DEBRIS_CONDITIONS = [
    "Metadata_cqc_debris_nucleus_outside_cell_is_outlier",
    "Metadata_cqc_debris_dim_nucleus_is_outlier",
    "Metadata_cqc_debris_small_nucleus_for_cell_is_outlier",
    "Metadata_cqc_debris_little_dna_in_nucleus_is_outlier",
]
SPECKLY_CHANNEL_FLAGS = [
    f"Metadata_cqc_speckly_{channel}" for channel in ("DNA", "ER", "AGP", "Mito")
]
# a cell with at least this many speckly channels is flagged
MIN_SPECKLY_CHANNELS = 1


def check_qc_parts(df: pd.DataFrame, name: str) -> None:
    """Raise if a part flag says a cell fails but its umbrella flag does not remove it.

    Debris must be set when any of the debris conditions is, and speckly channels when at
    least MIN_SPECKLY_CHANNELS channels are speckly. Part columns that are not in the
    profile are not checked.
    """
    rules = []
    debris = [c for c in DEBRIS_CONDITIONS if c in df]
    if debris:
        rules.append(
            ("Metadata_cqc_debris", df[debris].fillna(False).astype(bool).any(axis=1))
        )
    speckly = [c for c in SPECKLY_CHANNEL_FLAGS if c in df]
    if speckly:
        n_speckly = df[speckly].fillna(False).astype(bool).sum(axis=1)
        rules.append(
            ("Metadata_cqc_speckly_channels", n_speckly >= MIN_SPECKLY_CHANNELS)
        )
    for umbrella, expected in rules:
        missed = expected & ~df[umbrella].fillna(False).astype(bool)
        if missed.any():
            raise ValueError(
                f"{name}: {int(missed.sum())} cells fail the parts of {umbrella} but are not "
                f"flagged by it. Run 7a.single_cell_qc again for this patient."
            )


def check_qc_flags(columns: Iterable[str], name: str) -> None:
    """Raise if a profile does not have every QC flag, for example because 7a is out of date."""
    missing = sorted(set(QC_FILTERS) - set(columns))
    if missing:
        raise ValueError(
            f"{name} does not have the QC flags {missing}. Run 7a.single_cell_qc again for this patient."
        )
