"""All saved images in one Zarr store, with a DuckDB index to find each image.

``crops.py`` saves each crop as an ``.npz`` file and each whole-FOV image as a PNG, because
many threads and processes can write files at the same time. ``pack`` copies these files
into the database. The app reads from the database first and uses the files only for the
images that are not packed yet.

    cache/images.zarr     the pixels: one long 1-D array for each channel
        crops/dna, crops/agp        uint16
        crops/cell, crops/nuc       bool
        fov_mips/rgb                uint8 (height x width x 3, flattened)
    cache/images.duckdb   where each image starts in the arrays, and its size
        crops      (cell_key, patient, start, height, width)
        fov_mips   (patient, well_fov, start, height, width, full_height, full_width)

Each pack run writes from the start of a new chunk, so a run never changes a chunk that the
app can read at the same time. The app reads the index into memory and closes the database,
so it never locks the database.

    python image_db.py [--remove-files]
"""

import argparse
import pathlib

import duckdb
import numpy as np
import pandas as pd
import zarr
from PIL import Image

CHUNK = 2**18
CROP_CHANNELS = {"dna": "uint16", "agp": "uint16", "cell": "bool", "nuc": "bool"}
# images read into memory before they are written to the arrays
BATCH = 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS crops (
    cell_key VARCHAR PRIMARY KEY, patient VARCHAR,
    start BIGINT, height INTEGER, width INTEGER
);
CREATE TABLE IF NOT EXISTS fov_mips (
    patient VARCHAR, well_fov VARCHAR,
    start BIGINT, height INTEGER, width INTEGER,
    full_height INTEGER, full_width INTEGER,
    PRIMARY KEY (patient, well_fov)
);
"""


def db_paths(cache_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    cache_dir = pathlib.Path(cache_dir)
    return cache_dir / "images.duckdb", cache_dir / "images.zarr"


def _open_array(root: zarr.Group, name: str, dtype: str) -> zarr.Array:
    if name in root:
        return root[name]
    return root.create_array(
        name, shape=(0,), chunks=(CHUNK,), dtype=dtype, fill_value=0
    )


def _append(
    root: zarr.Group, arrays: dict[str, np.ndarray], dtypes: dict[str, str]
) -> int:
    """Write flat arrays of the same length from the start of a new chunk; returns the start."""
    first = _open_array(root, next(iter(arrays)), dtypes[next(iter(arrays))])
    start = -(-first.shape[0] // CHUNK) * CHUNK
    length = len(next(iter(arrays.values())))
    for name, values in arrays.items():
        array = _open_array(root, name, dtypes[name])
        array.resize((start + length,))
        array[start : start + length] = values
    return start


def _pack_crops(
    con: duckdb.DuckDBPyConnection, root: zarr.Group, cells: pd.DataFrame, crops_dir
) -> list[pathlib.Path]:
    from crops import crop_path  # isort: skip (needs paths)

    packed = {row[0] for row in con.execute("SELECT cell_key FROM crops").fetchall()}
    todo = [
        (key, patient, crop_path(crops_dir, key))
        for key, patient in zip(cells["cell_key"], cells["Metadata_patient"])
        if key not in packed
    ]
    todo = [item for item in todo if item[2].exists()]
    done = []
    for first in range(0, len(todo), BATCH):
        batch = todo[first : first + BATCH]
        pixels = {name: [] for name in CROP_CHANNELS}
        rows, offset = [], 0
        for key, patient, path in batch:
            with np.load(path) as saved:
                height, width = saved["dna"].shape
                for name in CROP_CHANNELS:
                    pixels[name].append(saved[name].astype(CROP_CHANNELS[name]).ravel())
            rows.append([key, patient, offset, height, width])
            offset += height * width
        start = _append(
            root.require_group("crops"),
            {name: np.concatenate(values) for name, values in pixels.items()},
            CROP_CHANNELS,
        )
        for row in rows:
            row[2] += start
        # the pixels are written first: a stopped run leaves unused pixels, not a bad index
        con.executemany("INSERT INTO crops VALUES (?, ?, ?, ?, ?)", rows)
        done += [path for _, _, path in batch]
        print(f"packed {len(done)}/{len(todo)} crops", flush=True)
    return done


def _pack_fov_mips(
    con: duckdb.DuckDBPyConnection, root: zarr.Group, fov_dir
) -> list[pathlib.Path]:
    packed = set(con.execute("SELECT patient, well_fov FROM fov_mips").fetchall())
    todo = [
        path
        for path in sorted(pathlib.Path(fov_dir).glob("*/*.png"))
        if (path.parent.name, path.stem) not in packed
    ]
    if not todo:
        return []
    pixels, rows, offset = [], [], 0
    for path in todo:
        with Image.open(path) as image:
            full_width, full_height = (
                int(v) for v in image.info["full_size"].split("x")
            )
            rgb = np.asarray(image.convert("RGB"))
        pixels.append(rgb.ravel())
        rows.append(
            [
                path.parent.name,
                path.stem,
                offset,
                *rgb.shape[:2],
                full_height,
                full_width,
            ]
        )
        offset += rgb.size
    start = _append(
        root.require_group("fov_mips"),
        {"rgb": np.concatenate(pixels)},
        {"rgb": "uint8"},
    )
    for row in rows:
        row[2] += start
    con.executemany("INSERT INTO fov_mips VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    print(f"packed {len(todo)} whole-FOV images", flush=True)
    return todo


def pack(
    cache_dir: pathlib.Path, cells: pd.DataFrame, remove_files: bool = False
) -> int:
    """Copy the saved crops and whole-FOV images that are not in the database yet."""
    cache_dir = pathlib.Path(cache_dir)
    db_path, zarr_path = db_paths(cache_dir)
    con = duckdb.connect(str(db_path))
    try:
        con.execute(SCHEMA)
        root = zarr.open_group(zarr_path, mode="a")
        done = _pack_crops(con, root, cells, cache_dir / "crops")
        done += _pack_fov_mips(con, root, cache_dir / "fov_mips")
    finally:
        con.close()
    if remove_files:
        # also the files of images packed before, e.g. by a run that stopped before removing them
        from crops import crop_path, fov_mip_path  # isort: skip (needs paths)

        index = ImageDB(cache_dir)
        done_files = set(done)
        done_files |= {crop_path(cache_dir / "crops", key) for key in index.crops}
        done_files |= {
            fov_mip_path(cache_dir / "fov_mips", *fov) for fov in index.fov_mips
        }
        for path in done_files:
            path.unlink(missing_ok=True)
    return len(done)


class ImageDB:
    """Read-only access to the packed images. Holds no lock on the database."""

    def __init__(self, cache_dir: pathlib.Path):
        self.db_path, self.zarr_path = db_paths(cache_dir)
        self.crops: dict[str, tuple[int, int, int]] = {}
        self.fov_mips: dict[tuple[str, str], tuple[int, ...]] = {}
        self._loaded = None
        self.reload()

    def reload(self) -> None:
        """Read the index again if a pack run changed it."""
        if not self.db_path.exists():
            return
        changed = self.db_path.stat().st_mtime
        if changed == self._loaded:
            return
        try:
            con = duckdb.connect(str(self.db_path), read_only=True)
        except duckdb.IOException:
            # a pack run has the database open: use the index we have
            return
        try:
            crops = con.execute(
                "SELECT cell_key, start, height, width FROM crops"
            ).fetchall()
            fovs = con.execute(
                "SELECT patient, well_fov, start, height, width, full_height, full_width "
                "FROM fov_mips"
            ).fetchall()
        finally:
            con.close()
        self.crops = {key: tuple(rest) for key, *rest in crops}
        self.fov_mips = {(patient, fov): tuple(rest) for patient, fov, *rest in fovs}
        self.root = zarr.open_group(self.zarr_path, mode="r")
        self._loaded = changed

    def has_crop(self, key: str) -> bool:
        if key not in self.crops:
            self.reload()
        return key in self.crops

    def crop(self, key: str) -> dict:
        start, height, width = self.crops[key]
        group = self.root["crops"]
        return {
            name: group[name][start : start + height * width].reshape(height, width)
            for name in CROP_CHANNELS
        }

    def has_fov_mip(self, patient: str, well_fov: str) -> bool:
        if (patient, well_fov) not in self.fov_mips:
            self.reload()
        return (patient, well_fov) in self.fov_mips

    def fov_mip(self, patient: str, well_fov: str) -> tuple[np.ndarray, int, int]:
        """The RGB image, and the full width and height of the FOV."""
        start, height, width, full_height, full_width = self.fov_mips[
            (patient, well_fov)
        ]
        rgb = self.root["fov_mips"]["rgb"][start : start + height * width * 3]
        return rgb.reshape(height, width, 3), full_width, full_height


def main() -> None:
    from paths import CACHE_DIR, CELLS_PATH  # isort: skip (sets sys.path)

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--remove-files",
        action="store_true",
        help="delete the .npz and PNG files after they are in the database",
    )
    args = parser.parse_args()
    n = pack(CACHE_DIR, pd.read_parquet(CELLS_PATH), args.remove_files)
    db_path, zarr_path = db_paths(CACHE_DIR)
    print(f"Packed {n} images into {zarr_path} (index: {db_path})")


if __name__ == "__main__":
    main()
