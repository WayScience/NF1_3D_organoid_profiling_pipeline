"""Save the crop of every cell ahead of time, so the app opens each crop from local disk.

Run ``prepare_cells.py`` first (the launcher does it on the first start). Crops that are
already saved or packed are skipped, so the run can be stopped and started again. At the
end, the saved images are packed into the Zarr store and DuckDB index (``image_db.py``).

    python precompute_crops.py [--workers 4] [--patients NF0014_T1 NF0018_T6] [--data-dir DIR] [--fov-mips] [--no-pack] [--remove-files]

``--fov-mips`` also saves the whole-FOV image of each FOV. That reads the full DNA and AGP
volumes, so it takes longer.
"""

import argparse
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from paths import CACHE_DIR, CELLS_PATH, CROPS_DIR, FOV_MIPS_DIR, default_data_dir  # isort: skip (sets sys.path)
from crops import crop_path, fov_mip_path, save_fov_crops, save_fov_mip  # isort: skip
from image_db import ImageDB, pack  # isort: skip


def save_fov(data_dir: pathlib.Path, fov: pd.DataFrame, fov_mip: bool, packed) -> int:
    saved = save_fov_crops(data_dir, CROPS_DIR, fov[~fov["cell_key"].isin(packed)])
    if fov_mip:
        save_fov_mip(
            data_dir,
            FOV_MIPS_DIR,
            *fov.iloc[0][["Metadata_patient", "Metadata_Experiment_WellFOV"]],
        )
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=pathlib.Path, default=default_data_dir())
    # the work is reading from the mount: a few FOVs at the same time are faster than one
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patients", nargs="+", help="only these patients")
    parser.add_argument(
        "--fov-mips", action="store_true", help="also save the whole-FOV images"
    )
    parser.add_argument(
        "--no-pack",
        action="store_true",
        help="do not pack the images into the database",
    )
    parser.add_argument(
        "--remove-files",
        action="store_true",
        help="delete the .npz and PNG files once they are in the database",
    )
    args = parser.parse_args()

    all_cells = pd.read_parquet(CELLS_PATH)
    cells = all_cells
    if args.patients:
        cells = cells[cells["Metadata_patient"].isin(args.patients)]
    db = ImageDB(CACHE_DIR)
    missing = ~cells["cell_key"].map(
        lambda key: key in db.crops or crop_path(CROPS_DIR, key).exists()
    )
    n_crops = missing.sum()
    if args.fov_mips:
        no_mip = cells.groupby(["Metadata_patient", "Metadata_Experiment_WellFOV"])[
            "cell_key"
        ].transform(
            lambda keys: (
                not (
                    (
                        fov := tuple(
                            cells.loc[
                                keys.index[0],
                                ["Metadata_patient", "Metadata_Experiment_WellFOV"],
                            ]
                        )
                    )
                    in db.fov_mips
                    or fov_mip_path(FOV_MIPS_DIR, *fov).exists()
                )
            )
        )
        missing |= no_mip.astype(bool)
    fovs = [
        group
        for _, group in cells[missing].groupby(
            ["Metadata_patient", "Metadata_Experiment_WellFOV"]
        )
    ]
    print(
        f"{n_crops} of {len(cells)} crops to save, in {len(fovs)} FOVs "
        f"({args.workers} at a time), to {CROPS_DIR}",
        flush=True,
    )

    start, saved, failed = time.time(), 0, []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(
                save_fov, args.data_dir, fov, args.fov_mips, db.crops.keys()
            ): fov
            for fov in fovs
        }
        for done, future in enumerate(as_completed(futures), start=1):
            fov = futures[future]
            name = "/".join(
                fov.iloc[0][["Metadata_patient", "Metadata_Experiment_WellFOV"]]
            )
            try:
                saved += future.result()
            except Exception as error:
                failed.append(name)
                print(f"Could not save the crops of {name}: {error}", flush=True)
            # pack as the run goes, so a stopped run leaves most images in the database
            if not args.no_pack and done % 250 == 0:
                pack(CACHE_DIR, all_cells, args.remove_files)
            if done % 25 == 0 or done == len(fovs):
                elapsed = time.time() - start
                left = elapsed / done * (len(fovs) - done)
                print(
                    f"{done}/{len(fovs)} FOVs, {saved} crops, "
                    f"{elapsed / 60:.0f} min so far, about {left / 60:.0f} min left",
                    flush=True,
                )
    print(f"Saved {saved} crops. FOVs that failed: {failed or 'none'}", flush=True)
    if not args.no_pack:
        pack(CACHE_DIR, all_cells, args.remove_files)


if __name__ == "__main__":
    main()
