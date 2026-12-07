"""2D crops of single objects from the 3D images and masks, with a cache.

A crop is a max projection over z of one object's bounding box (the union of the
cell and nucleus boxes, so a nucleus outside its cell is still in view):

- ``dna`` / ``agp``: max projection of the DNA (405) and AGP (555) channels
- ``cell`` / ``nuc``: the object's own cell and nucleus masks, projected

Reading a crop opens the full TIFF volumes, which is slow on a network mount.
``get_crop`` keeps every crop in memory and, when ``cache_dir`` is given, as a small
compressed ``.npz`` on disk, so later runs do not read the TIFFs again.
Delete the cache folder (or pass ``rebuild=True``) after the images or masks change.
"""

import pathlib
from functools import lru_cache

import numpy as np
import pandas as pd
import tifffile

CHANNEL_CODES = {"DNA": "405", "AGP": "555"}

_crop_memory_cache: dict = {}


def fov_dir_name(well_fov: str) -> str:
    """Metadata stores the well-FOV as e.g. ``C10_1``; directories on disk use ``C10-1``."""
    return well_fov.replace("_", "-")


@lru_cache(maxsize=32)
def open_volume(path: str) -> np.ndarray:
    """Memory-map a TIFF volume, or read it fully when it cannot be memory-mapped."""
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        # compressed or non-contiguous TIFF: fall back to a full read
        return tifffile.imread(path)


def volume_path(patient_dir: pathlib.Path, well_fov: str, kind: str) -> str:
    """Path of a channel image (``DNA``, ``AGP``) or a mask (``cell``, ``nuclei``, ...)."""
    fov = fov_dir_name(well_fov)
    if kind in CHANNEL_CODES:
        return str(
            pathlib.Path(patient_dir)
            / "zstack_images"
            / fov
            / f"{fov}_{CHANNEL_CODES[kind]}.tif"
        )
    return str(
        pathlib.Path(patient_dir) / "segmentation_masks" / fov / f"{kind}_mask.tiff"
    )


def object_bbox(row: pd.Series, pad_xy: int = 0, shape=None) -> tuple:
    """Union of the cell and nucleus bounding boxes as (z, y, x) slices, padded in x and y."""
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


def read_crop(patient_dir: pathlib.Path, row: pd.Series, pad_xy: int = 30) -> dict:
    """Read one object's crop from the TIFF volumes (slow: reads from the image server)."""
    well_fov, oid = row["Metadata_Experiment_WellFOV"], row["Metadata_Object_ObjectID"]
    dna_vol = open_volume(volume_path(patient_dir, well_fov, "DNA"))
    bbox = object_bbox(row, pad_xy=pad_xy, shape=dna_vol.shape)
    return {
        "dna": np.asarray(dna_vol[bbox]).max(axis=0),
        "agp": np.asarray(
            open_volume(volume_path(patient_dir, well_fov, "AGP"))[bbox]
        ).max(axis=0),
        "cell": (
            np.asarray(open_volume(volume_path(patient_dir, well_fov, "cell"))[bbox])
            == oid
        ).any(axis=0),
        "nuc": (
            np.asarray(open_volume(volume_path(patient_dir, well_fov, "nuclei"))[bbox])
            == oid
        ).any(axis=0),
    }


def get_crop(
    patient_dir: pathlib.Path,
    row: pd.Series,
    pad_xy: int = 30,
    cache_dir: pathlib.Path | None = None,
    rebuild: bool = False,
) -> dict:
    """Crop for one object: from memory, then from the on-disk cache, then from the TIFFs."""
    well_fov, oid = (
        row["Metadata_Experiment_WellFOV"],
        int(row["Metadata_Object_ObjectID"]),
    )
    key = (str(patient_dir), well_fov, oid, pad_xy)
    if key in _crop_memory_cache and not rebuild:
        return _crop_memory_cache[key]
    cache_path = None
    if cache_dir is not None:
        cache_dir = pathlib.Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{well_fov}_obj{oid}_pad{pad_xy}.npz"
    if cache_path is not None and cache_path.exists() and not rebuild:
        with np.load(cache_path) as cached:
            crop = {name: cached[name] for name in cached.files}
    else:
        crop = read_crop(patient_dir, row, pad_xy)
        if cache_path is not None:
            np.savez_compressed(cache_path, **crop)
    _crop_memory_cache[key] = crop
    return crop


def normalize_for_display(img: np.ndarray) -> np.ndarray:
    """Scale to 0-1 between the 1st and 99.5th percentile."""
    lo, hi = np.percentile(img, (1, 99.5))
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def draw_crop(ax, crop: dict) -> None:
    """DNA in grey, AGP in magenta; cell outline in yellow, nucleus outline in red."""
    dna, agp = normalize_for_display(crop["dna"]), normalize_for_display(crop["agp"])
    ax.imshow(np.clip(np.stack([dna + 0.7 * agp, dna, dna + 0.7 * agp], axis=-1), 0, 1))
    if crop["cell"].any():
        ax.contour(crop["cell"], levels=[0.5], colors="yellow", linewidths=0.9)
    if crop["nuc"].any():
        ax.contour(crop["nuc"], levels=[0.5], colors="red", linewidths=0.9)
