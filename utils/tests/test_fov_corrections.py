import pandas as pd
from image_analysis_3D.file_utils.fov_corrections import (
    correct_fov_metadata,
    fov_folder_name,
)


def _profile():
    return pd.DataFrame(
        {
            "Metadata_Experiment_WellID": ["E-3", "E3", "E5"],
            "Metadata_Imaging_FieldID": ["1", "1", "2"],
            "image_set": ["E-3", "E3-1", "E5-2"],
        }
    )


def test_corrects_only_the_mislabeled_fov():
    df = _profile()
    out = correct_fov_metadata(df, "NF0018_T6")
    assert out["Metadata_Experiment_WellID"].tolist() == ["E5", "E3", "E5"]
    assert out["Metadata_Imaging_FieldID"].tolist() == ["3", "1", "2"]
    assert out["image_set"].tolist() == ["E5-3", "E3-1", "E5-2"]
    pd.testing.assert_frame_equal(df, _profile())  # input is not modified


def test_other_patients_and_profiles_without_well_columns():
    pd.testing.assert_frame_equal(
        correct_fov_metadata(_profile(), "NF0014_T1"), _profile()
    )
    out = correct_fov_metadata(_profile()[["image_set"]], "NF0018_T6")
    assert out["image_set"].tolist() == ["E5-3", "E3-1", "E5-2"]


def test_fov_folder_name():
    assert fov_folder_name("NF0018_T6", "E5_3") == "E-3"
    assert fov_folder_name("NF0018_T6", "E5-3") == "E-3"
    assert fov_folder_name("NF0018_T6", "E3_1") == "E3-1"
    assert fov_folder_name("NF0014_T1", "E5_3") == "E5-3"


def test_fov_folder_name_before_correction():
    # profiles that step 6 has not corrected yet keep the folder name and a field number
    assert fov_folder_name("NF0018_T6", "E-3_1") == "E-3"
    assert fov_folder_name("NF0018_T6", "E-3-1") == "E-3"
    assert fov_folder_name("NF0018_T6", "E-3") == "E-3"
    assert fov_folder_name("NF0018_T6", "E3-1") == "E3-1"
    assert fov_folder_name("NF0014_T1", "E-3_1") == "E-3-1"
