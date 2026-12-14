import pandas as pd
import pytest
from image_analysis_3D.file_utils.qc_flags import (
    DEBRIS_CONDITIONS,
    QC_FILTERS,
    SPECKLY_CHANNEL_FLAGS,
    check_qc_parts,
)


def flags(**set_true):
    """One cell with every QC flag False except the ones given."""
    columns = [*QC_FILTERS, *DEBRIS_CONDITIONS, *SPECKLY_CHANNEL_FLAGS]
    return pd.DataFrame([{c: set_true.get(c, False) for c in columns}])


def test_umbrella_flags_that_match_their_parts_pass():
    check_qc_parts(flags(), "cell")
    check_qc_parts(
        flags(
            Metadata_cqc_debris_dim_nucleus_is_outlier=True,
            Metadata_cqc_debris=True,
            Metadata_cqc_speckly_DNA=True,
            Metadata_cqc_speckly_ER=True,
            Metadata_cqc_speckly_channels=True,
        ),
        "cell",
    )
    # one speckly channel does not remove a cell
    check_qc_parts(flags(Metadata_cqc_speckly_DNA=True), "cell")


@pytest.mark.parametrize(
    "parts",
    [
        {"Metadata_cqc_debris_nucleus_outside_cell_is_outlier": True},
        {"Metadata_cqc_speckly_AGP": True, "Metadata_cqc_speckly_Mito": True},
    ],
)
def test_part_flag_without_its_umbrella_flag_is_refused(parts):
    with pytest.raises(ValueError, match="not flagged"):
        check_qc_parts(flags(**parts), "cell")
