"""Paths used by the crop QC app."""

import pathlib
import sys

APP_DIR = pathlib.Path(__file__).resolve().parents[1]
STAGE_DIR = APP_DIR.parent
ROOT_DIR = STAGE_DIR.parent
# use the repository utilities without installing the full pipeline environment
sys.path.insert(0, str(ROOT_DIR / "utils" / "src"))

APP_DATA_DIR = STAGE_DIR / "data" / "crop_qc"
# UMAP and PCA coordinates, shared with 7b (ignored by git)
EMBEDDING_DIR = STAGE_DIR / "data" / "embeddings"
# tracked by git: the manual labels
LABELS_PATH = APP_DATA_DIR / "manual_crop_qc_labels.parquet"
# ignored by git: everything that can be computed again
CACHE_DIR = APP_DATA_DIR / "cache"
CELLS_PATH = CACHE_DIR / "cells.parquet"
SOURCES_PATH = CACHE_DIR / "sources.json"
# coordinates of every embedding set, by cell_key
EMBEDDING_SETS_PATH = CACHE_DIR / "embedding_sets.parquet"
CROPS_DIR = CACHE_DIR / "crops"
# whole-FOV max projections (CropStore finds them next to CROPS_DIR)
FOV_MIPS_DIR = CACHE_DIR / "fov_mips"


def default_data_dir() -> pathlib.Path:
    """The patient folders on the bandicoot mount, or in the repository without the mount."""
    mount = pathlib.Path("~/mnt/bandicoot/NF1_organoid_data/data").expanduser()
    return mount if mount.exists() else ROOT_DIR / "data"
