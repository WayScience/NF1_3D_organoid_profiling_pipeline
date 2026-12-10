"""Max-projection crops: read on demand, saved on local disk, and drawn as PNG.

The first crop of a FOV is slow, because its volumes come from the network mount. After a
crop is opened, a background thread saves the other crops of the same FOV.
``precompute_crops.py`` saves every crop ahead of time. ``image_db.py`` packs the saved
files into one Zarr store with a DuckDB index; the app reads packed images from there first.
"""

import base64
import io
import os
import pathlib
import threading
from collections import defaultdict

import numpy as np
import pandas as pd
from image_db import ImageDB
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from scipy.ndimage import binary_erosion

from image_analysis_3D.visualization_utils.crop_utils import (  # isort: skip
    normalize_for_display,
    object_bbox,
    open_volume,
    read_crop,
    read_fov_crops,
    volume_path,
)

# the whole-FOV image is made smaller than this, in pixels, to load fast
FOV_MIP_SIZE = 1024


def fov_mip_path(fov_dir: pathlib.Path, patient: str, well_fov: str) -> pathlib.Path:
    return pathlib.Path(fov_dir) / patient / f"{well_fov}.png"


def make_fov_mip(data_dir: pathlib.Path, patient: str, well_fov: str) -> Image.Image:
    """Max projection of the whole FOV: DNA grey, AGP magenta, as in the crops."""
    patient_dir = pathlib.Path(data_dir) / patient
    dna, agp = (
        normalize_for_display(
            np.asarray(open_volume(volume_path(patient_dir, well_fov, kind))).max(
                axis=0
            )
        )
        for kind in ("DNA", "AGP")
    )
    magenta = dna + 0.7 * agp
    image = Image.fromarray(to_uint8(np.stack([magenta, dna, magenta], axis=-1)))
    image.thumbnail((FOV_MIP_SIZE, FOV_MIP_SIZE), Image.Resampling.LANCZOS)
    # the full size is kept in the PNG, so the boxes of the cells can be drawn in full-size pixels
    image.info["full_size"] = f"{dna.shape[1]}x{dna.shape[0]}"
    return image


def save_fov_mip(
    data_dir: pathlib.Path, fov_dir: pathlib.Path, patient: str, well_fov: str
) -> bool:
    """Save the whole-FOV image if it is not saved yet; returns True when it was made."""
    path = fov_mip_path(fov_dir, patient, well_fov)
    if path.exists():
        return False
    image = make_fov_mip(data_dir, patient, well_fov)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    meta = PngInfo()
    meta.add_text("full_size", image.info["full_size"])
    image.save(temporary, format="PNG", pnginfo=meta)
    os.replace(temporary, path)
    return True


def crop_path(crops_dir: pathlib.Path, key: str) -> pathlib.Path:
    """Saved crop of a cell: ``crops/{patient}/{rest of the cell key}.npz``."""
    patient, *rest = key.split("|")
    return pathlib.Path(crops_dir) / patient / ("_".join(rest) + ".npz")


def save_crop(path: pathlib.Path, crop: dict) -> None:
    """Write through a temporary file, so a stopped run leaves no broken crop."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as file:
        np.savez_compressed(file, **crop)
    os.replace(temporary, path)


def save_fov_crops(
    data_dir: pathlib.Path, crops_dir: pathlib.Path, fov_cells: pd.DataFrame
) -> int:
    """Save the crops of one FOV's cells that are not saved yet; returns how many were saved."""
    paths = [crop_path(crops_dir, key) for key in fov_cells["cell_key"]]
    missing = [not path.exists() for path in paths]
    if not any(missing):
        return 0
    todo = fov_cells[missing]
    patient = todo["Metadata_patient"].iloc[0]
    crops = read_fov_crops(pathlib.Path(data_dir) / patient, todo)
    for path, crop in zip((path for path, m in zip(paths, missing) if m), crops):
        save_crop(path, crop)
    return len(crops)


class CropStore:
    def __init__(
        self, cells: pd.DataFrame, data_dir: pathlib.Path, crops_dir: pathlib.Path
    ):
        self.cells = cells.set_index("cell_key", drop=False)
        self.data_dir = pathlib.Path(data_dir)
        self.crops_dir = pathlib.Path(crops_dir)
        # the packed images (Zarr + DuckDB) next to the crop folder
        self.db = ImageDB(self.crops_dir.parent)
        self.fov_keys = {
            fov: list(group["cell_key"])
            for fov, group in cells.groupby(
                ["Metadata_patient", "Metadata_Experiment_WellFOV"]
            )
        }
        # one reader per FOV, so a volume is not read twice at the same time
        self._fov_locks = defaultdict(threading.Lock)
        self._waiting: list[tuple] = []
        self._wake = threading.Condition()
        threading.Thread(target=self._fill_cache, daemon=True).start()

    def path(self, key: str) -> pathlib.Path:
        return crop_path(self.crops_dir, key)

    def fov_mip(self, key: str) -> dict:
        """The whole-FOV image of a cell, and the boxes of the FOV's cells in full-size pixels."""
        fov = self.fov(key)
        if self.db.has_fov_mip(*fov):
            rgb, width, height = self.db.fov_mip(*fov)
            uri = png_uri(rgb)
        else:
            path = fov_mip_path(self.crops_dir.parent / "fov_mips", *fov)
            if not path.exists():
                with self._fov_locks[fov]:
                    save_fov_mip(self.data_dir, path.parents[1], *fov)
            with Image.open(path) as image:
                width, height = (int(v) for v in image.info["full_size"].split("x"))
            uri = (
                "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
            )
        boxes = []
        for other in self.fov_keys[fov]:
            row = self.cells.loc[other]
            box = object_bbox(row)
            boxes.append([other, box[2].start, box[1].start, box[2].stop, box[1].stop])
        return {
            "image": uri,
            "width": width,
            "height": height,
            "boxes": boxes,
        }

    def fov(self, key: str) -> tuple:
        row = self.cells.loc[key]
        return row["Metadata_patient"], row["Metadata_Experiment_WellFOV"]

    def get(self, key: str) -> dict:
        if self.db.has_crop(key):
            return self.db.crop(key)
        path = self.path(key)
        if not path.exists():
            with self._fov_locks[self.fov(key)]:
                if not path.exists():
                    save_crop(path, self._read(key))
        with np.load(path) as saved:
            return {name: saved[name] for name in saved.files}

    def _read(self, key: str) -> dict:
        row = self.cells.loc[key]
        return read_crop(self.data_dir / row["Metadata_patient"], row)

    def cache_fov(self, key: str) -> None:
        """Save the other crops of this cell's FOV in the background, the newest FOV first."""
        fov = self.fov(key)
        with self._wake:
            if fov in self._waiting:
                self._waiting.remove(fov)
            self._waiting.append(fov)
            self._wake.notify()

    def _fill_cache(self) -> None:
        while True:
            with self._wake:
                while not self._waiting:
                    self._wake.wait()
                fov = self._waiting[-1]
            try:
                # the whole FOV in one read of each volume
                todo = [k for k in self.fov_keys[fov] if not self.db.has_crop(k)]
                with self._fov_locks[fov]:
                    save_fov_crops(self.data_dir, self.crops_dir, self.cells.loc[todo])
            except Exception as error:
                print(f"Could not cache the crops of {fov}: {error}", flush=True)
            with self._wake:
                if fov in self._waiting:
                    self._waiting.remove(fov)


def png_uri(image: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def to_uint8(image: np.ndarray) -> np.ndarray:
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def outline(mask: np.ndarray) -> np.ndarray:
    return mask & ~binary_erosion(mask)


def render(crop: dict) -> dict:
    """PNGs of a crop, with the colors of ``crop_utils.draw_crop``; outlines are a separate layer."""
    dna, agp = normalize_for_display(crop["dna"]), normalize_for_display(crop["agp"])
    magenta = dna + 0.7 * agp
    outlines = np.zeros((*dna.shape, 4), dtype=np.uint8)
    outlines[outline(crop["cell"])] = (255, 255, 0, 255)
    outlines[outline(crop["nuc"])] = (255, 0, 0, 255)
    return {
        "composite": png_uri(to_uint8(np.stack([magenta, dna, magenta], axis=-1))),
        "dna": png_uri(to_uint8(dna)),
        "agp": png_uri(to_uint8(agp)),
        "outlines": png_uri(outlines),
        "height": dna.shape[0],
        "width": dna.shape[1],
        # each crop has its own contrast, so a dim object looks bright: show the real values
        "range": {
            name: [round(float(v)) for v in np.percentile(crop[name], (1, 99.5))]
            for name in ("dna", "agp")
        },
    }
