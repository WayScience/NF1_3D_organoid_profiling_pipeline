"""Tests of the crop QC app on a small synthetic patient."""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import tifffile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import paths  # noqa: E402, F401  isort: skip
import prepare_cells  # noqa: E402  isort: skip
from app import create_app  # noqa: E402  isort: skip
from crops import CropStore, save_fov_crops  # noqa: E402  isort: skip
from image_db import CHUNK, ImageDB, pack  # noqa: E402  isort: skip
from labels import LabelStore  # noqa: E402  isort: skip


def make_cells(shift=0):
    """Two objects in one FOV: the first passes QC, the second is debris."""
    rows = []
    for object_id, start in ((1, 10), (2, 60)):
        row = {
            "Metadata_patient": "P1",
            "Metadata_Experiment_WellFOV": "C4_1",
            "Metadata_Object_ObjectID": float(object_id),
            "Metadata_Experiment_Treatment": "DMSO",
            "Metadata_Biology_TumorType": "cNF",
            "Metadata_Microscopy_XResolutionUm": 0.1,
            "Metadata_cqc_debris": object_id == 2,
        }
        for compartment, pad in (("Cell", 0), ("Nuclei", 5)):
            for axis in "ZYX":
                low, high = (0, 2) if axis == "Z" else (start + pad, start + 19 - pad)
                row[f"Metadata_Location_{compartment}_Min{axis}"] = low
                row[f"Metadata_Location_{compartment}_Max{axis}"] = high + shift
        rows.append(row)
    df = pd.DataFrame(rows)
    for flag in prepare_cells.QC_FILTERS:
        if flag not in df:
            df[flag] = False
    cells = prepare_cells.add_keys(prepare_cells.describe_cells(df))
    for column in ("UMAP1", "UMAP2", "PC1", "PC2", "PC1_variance", "PC2_variance"):
        cells[column] = 0.5
    return cells


@pytest.fixture
def setup(tmp_path):
    cells = make_cells()
    images = tmp_path / "data" / "P1" / "zstack_images" / "C4-1"
    masks = tmp_path / "data" / "P1" / "segmentation_masks" / "C4-1"
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    cell_mask = np.zeros((3, 100, 100), dtype=np.uint16)
    nuclei_mask = cell_mask.copy()
    for object_id, start in ((1, 10), (2, 60)):
        cell_mask[:, start : start + 20, start : start + 20] = object_id
        nuclei_mask[:, start + 5 : start + 15, start + 5 : start + 15] = object_id
    for code in ("405", "555"):
        tifffile.imwrite(images / f"C4-1_{code}.tif", nuclei_mask * 100)
    tifffile.imwrite(masks / "cell_mask.tiff", cell_mask)
    tifffile.imwrite(masks / "nuclei_mask.tiff", nuclei_mask)
    crops = CropStore(cells, tmp_path / "data", tmp_path / "crops")
    labels = LabelStore(tmp_path / "labels.parquet")
    return cells, crops, labels, create_app(cells, crops, labels).test_client()


def test_qc_result():
    assert make_cells()["qc_result"].tolist() == ["passed", "debris"]


def test_filter_that_did_not_run_is_missing_and_not_false(setup):
    from app import untested_filters

    cells, crops, labels, _ = setup
    assert untested_filters(cells) == []
    cells["Metadata_cqc_debris"] = pd.array([pd.NA, pd.NA], dtype="boolean")
    assert "debris" in untested_filters(cells)[0]
    client = create_app(cells, crops, labels).test_client()
    assert client.get("/api/cells").json["flags"] == [[], []]
    request = {"key": cells["cell_key"][0], "annotator": "a", "label": "pass"}
    assert client.post("/api/label", json=request).status_code == 200
    assert pd.read_parquet(labels.path)["Metadata_cqc_debris"].isna().all()


def test_crop_has_only_the_mask_of_the_object_and_is_cached(setup, monkeypatch):
    cells, crops, _, client = setup
    key = cells["cell_key"][0]
    assert client.get("/api/crop", query_string={"key": key}).status_code == 200
    assert crops.get(key)["cell"].sum() == 20 * 20

    monkeypatch.setattr(crops, "_read", lambda key: pytest.fail("read the TIFFs again"))
    assert crops.get(key)["nuc"].sum() == 10 * 10


def test_precomputed_crops_are_used_by_the_app(setup, tmp_path, monkeypatch):
    cells, crops, _, _ = setup
    precomputed = tmp_path / "precomputed"
    assert save_fov_crops(tmp_path / "data", precomputed, cells) == 2
    assert save_fov_crops(tmp_path / "data", precomputed, cells) == 0  # already saved
    store = CropStore(cells, tmp_path / "data", precomputed)
    monkeypatch.setattr(store, "_read", lambda key: pytest.fail("read the TIFFs"))
    for key in cells["cell_key"]:
        saved, direct = store.get(key), crops._read(key)
        for name in direct:
            np.testing.assert_array_equal(saved[name], direct[name])


def test_whole_fov_image_and_boxes(setup):
    cells, crops, _, client = setup
    response = client.get("/api/fov", query_string={"key": cells["cell_key"][0]})
    assert response.status_code == 200
    fov = response.json
    assert (fov["width"], fov["height"]) == (100, 100)
    assert fov["image"].startswith("data:image/png;base64,")
    # boxes in full-size pixels: x0, y0, x1, y1 of the union of the cell and nucleus boxes
    assert [box[1:] for box in fov["boxes"]] == [[10, 10, 30, 30], [60, 60, 80, 80]]
    assert [box[0] for box in fov["boxes"]] == cells["cell_key"].tolist()
    cached = list((crops.crops_dir.parent / "fov_mips").rglob("*.png"))
    assert len(cached) == 1
    assert client.get("/api/fov", query_string={"key": "nope"}).status_code == 404


def test_packed_images_are_read_from_the_database(setup, tmp_path, monkeypatch):
    cells, crops, _, client = setup
    first, second = cells["cell_key"]
    expected = {key: crops.get(key) for key in cells["cell_key"]}
    fov = client.get("/api/fov", query_string={"key": first}).json
    (
        tmp_path / "crops" / "P1" / (second.split("|", 1)[1].replace("|", "_") + ".npz")
    ).unlink()

    # the first run packs one crop and the whole-FOV image, and removes their files
    assert pack(tmp_path, cells, remove_files=True) == 2
    assert not list(tmp_path.rglob("*.npz")) and not list(tmp_path.rglob("*.png"))
    crops.get(second)  # saved again as a file
    assert pack(tmp_path, cells) == 1
    assert pack(tmp_path, cells) == 0
    db = ImageDB(tmp_path)
    # each run starts a new chunk, so a run never writes over a chunk the app reads
    assert sorted(start for start, _, _ in db.crops.values()) == [0, CHUNK]

    store = CropStore(cells, tmp_path / "data", tmp_path / "crops")
    monkeypatch.setattr(store, "_read", lambda key: pytest.fail("read the TIFFs"))
    monkeypatch.setattr(
        "crops.save_fov_mip", lambda *a: pytest.fail("made the FOV image")
    )
    for key, crop in expected.items():
        packed = store.get(key)
        for name in crop:
            np.testing.assert_array_equal(packed[name], crop[name])
            assert packed[name].dtype == crop[name].dtype
    again = store.fov_mip(first)
    assert {k: again[k] for k in ("width", "height", "boxes")} == {
        k: fov[k] for k in ("width", "height", "boxes")
    }


def test_embedding_set_is_aligned_to_the_cells(setup):
    cells, crops, labels, _ = setup
    # only the second cell is in the set
    sets = pd.DataFrame(
        {
            "cell_key": [cells["cell_key"][1]],
            "UMAP1": [1.5],
            "UMAP2": [2.5],
            "PC1": [3.0],
            "PC2": [4.0],
            "PC1_variance": [0.3],
            "PC2_variance": [0.1],
            "set": ["norm_all_with_sarco"],
        }
    )
    client = create_app(cells, crops, labels, embedding_sets=sets).test_client()
    listed = client.get("/api/cells").json["embedding_sets"]
    assert [(s["name"], s["n"]) for s in listed] == [("norm_all_with_sarco", 1)]
    assert "with SARCO219_T2" in listed[0]["label"]
    body = client.get(
        "/api/embedding", query_string={"set": "norm_all_with_sarco"}
    ).json
    assert body["umap"] == [[None, 1.5], [None, 2.5]]
    assert body["pca"] == [[None, 3.0], [None, 4.0]]
    assert client.get("/api/embedding", query_string={"set": "nope"}).status_code == 404


def test_labels_are_saved_replaced_and_removed(setup):
    cells, _, labels, client = setup
    request = {"key": cells["cell_key"][1], "annotator": "a", "label": "pass"}
    assert client.post("/api/label", json=request).status_code == 200
    request |= {"label": "fail", "note": "debris"}
    assert client.post("/api/label", json=request).status_code == 200

    saved = pd.read_parquet(labels.path)
    assert len(saved) == 1
    assert saved["manual_qc"][0] == "fail"
    assert saved["Metadata_Object_ObjectID"][0] == 2
    assert bool(saved["Metadata_cqc_debris"][0])
    # labels survive a restart, and belong to one annotator
    again = LabelStore(labels.path)
    assert again.for_annotator("a")[request["key"]] == {
        "label": "fail",
        "note": "debris",
    }
    assert again.for_annotator("b") == {}

    assert client.post("/api/label", json=request | {"label": None}).status_code == 200
    assert LabelStore(labels.path).for_annotator("a") == {}


@pytest.mark.parametrize(
    "change, status",
    [({"annotator": " "}, 400), ({"label": "maybe"}, 400), ({"key": "other"}, 404)],
)
def test_bad_labels_are_refused(setup, change, status):
    cells, _, labels, client = setup
    request = {"key": cells["cell_key"][0], "annotator": "a", "label": "pass"}
    assert client.post("/api/label", json=request | change).status_code == status
    assert not labels.path.exists()


def test_new_segmentation_does_not_take_old_labels(setup):
    cells, _, labels, client = setup
    request = {"key": cells["cell_key"][0], "annotator": "a", "label": "pass"}
    client.post("/api/label", json=request)
    assert labels.unmatched(cells["cell_key"]) == 0
    assert labels.unmatched(make_cells(shift=1)["cell_key"]) == 1


def test_cells_have_their_tumor_type(setup):
    _, _, _, client = setup
    assert client.get("/api/cells").json["tumor_type"] == ["cNF", "cNF"]
