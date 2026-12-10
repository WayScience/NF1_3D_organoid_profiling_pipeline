"""The single-cell QC flags that remove a cell.

Step 8 (normalization) drops the cells with any of these flags, and 7b (QC summary) counts them
as failed. Both read this list, so "passed" means the same cells in the figures and the profiles.
"""

from collections.abc import Iterable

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


def check_qc_flags(columns: Iterable[str], name: str) -> None:
    """Raise if a profile does not have every QC flag, for example because 7a is out of date."""
    missing = sorted(set(QC_FILTERS) - set(columns))
    if missing:
        raise ValueError(
            f"{name} does not have the QC flags {missing}. Run 7a.single_cell_qc again for this patient."
        )
