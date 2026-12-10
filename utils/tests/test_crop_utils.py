import numpy as np
import pandas as pd
import tifffile
from image_analysis_3D.visualization_utils import crop_utils


def test_read_fov_crops_matches_read_crop(tmp_path):
    rng = np.random.default_rng(0)
    patient_dir = tmp_path / "P1"
    labels = np.zeros((4, 80, 90), dtype=np.uint16)
    labels[1:3, 5:20, 6:25] = 1
    labels[0:4, 50:75, 60:88] = 2
    for kind in ("cell", "nuclei"):
        folder = patient_dir / "segmentation_masks" / "C4-1"
        folder.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(folder / f"{kind}_mask.tiff", labels)
    folder = patient_dir / "zstack_images" / "C4-1"
    folder.mkdir(parents=True)
    for code in ("405", "555"):
        tifffile.imwrite(
            folder / f"C4-1_{code}.tif",
            rng.integers(0, 60000, labels.shape, dtype=np.uint16),
        )
    rows = []
    for oid, (z0, z1, y0, y1, x0, x1) in (
        (1, (1, 2, 5, 19, 6, 24)),
        (2, (0, 3, 50, 74, 60, 87)),
    ):
        row = {
            "Metadata_Experiment_WellFOV": "C4_1",
            "Metadata_Object_ObjectID": float(oid),
        }
        for compartment in ("Cell", "Nuclei"):
            for axis, lo, hi in (("Z", z0, z1), ("Y", y0, y1), ("X", x0, x1)):
                row[f"Metadata_Location_{compartment}_Min{axis}"] = lo
                row[f"Metadata_Location_{compartment}_Max{axis}"] = hi
        rows.append(row)
    fov_df = pd.DataFrame(rows)

    crops = crop_utils.read_fov_crops(patient_dir, fov_df, pad_xy=10)
    for (_, row), crop in zip(fov_df.iterrows(), crops):
        expected = crop_utils.read_crop(patient_dir, row, pad_xy=10)
        assert expected.keys() == crop.keys()
        for name in expected:
            np.testing.assert_array_equal(crop[name], expected[name])
