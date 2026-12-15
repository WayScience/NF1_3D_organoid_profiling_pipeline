"""Corrections for fields of view (FOVs) whose folder name has a wrong well.

The images, masks and extracted features keep the folder name from the acquisition.
Only the well metadata is corrected, when the profiles are annotated (step 6).
``fov_folder_name`` goes back from the corrected name to the folder on disk.
"""

import pandas as pd

# (patient, folder name on disk) -> corrected well-FOV
#
# NF0018_T6 "E-3": the raw folder name has no column number. It is ASSUMED to be E5-3,
# because E5 is the only imaged well of row E with no FOV 3. This was not confirmed with the
# acquisition notes. The images differ from E3-1, E3-2, E3-3 and E3-4.
FOV_CORRECTIONS = {
    ("NF0018_T6", "E-3"): "E5-3",
}


def correct_fov_metadata(df: pd.DataFrame, patient: str) -> pd.DataFrame:
    """
    Correct the well and FOV columns of a combined profile (before annotation).

    ``image_set`` is corrected, and also ``Metadata_Experiment_WellID`` and
    ``Metadata_Imaging_FieldID`` when the profile has them. Other columns, such as
    ``Metadata_Experiment_ImageSet``, keep the name from the acquisition.

    Parameters
    ----------
    df : pd.DataFrame
        Combined profile of one patient.
    patient : str
        Patient ID, e.g. ``NF0018_T6``.

    Returns
    -------
    pd.DataFrame
        Copy of the profile with corrected names.
    """
    df = df.copy()
    for (corrected_patient, folder), well_fov in FOV_CORRECTIONS.items():
        if corrected_patient != patient:
            continue
        if "image_set" in df.columns:
            df.loc[df["image_set"] == folder, "image_set"] = well_fov
        if "Metadata_Experiment_WellID" in df.columns:
            # a folder name without a column number is stored whole as the well ID
            rows = df["Metadata_Experiment_WellID"] == folder
            well, field = well_fov.split("-")
            df.loc[rows, "Metadata_Experiment_WellID"] = well
            df.loc[rows, "Metadata_Imaging_FieldID"] = field
    return df


def fov_folder_name(patient: str, well_fov: str) -> str:
    """Folder on disk for a well-FOV, given as ``C11_4`` or ``C11-4``.

    Both the corrected name (``E5-3``) and the name a profile has before step 6
    corrects it (the folder and a field number, ``E-3_1``) give the folder.
    """
    well_fov = str(well_fov).replace("_", "-")
    for (corrected_patient, folder), corrected in FOV_CORRECTIONS.items():
        if corrected_patient != patient:
            continue
        if well_fov in (corrected, folder) or well_fov.rsplit("-", 1)[0] == folder:
            return folder
    return well_fov
