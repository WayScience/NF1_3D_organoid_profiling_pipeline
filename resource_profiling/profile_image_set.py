#!/usr/bin/env python3
"""Run a full ZEDProfiler featurization of one image set and write nothing.

This does the same work as `main()` in
`3b.nextflow_production/scripts/run_zedprofiler_image_set.py`: it loads every
channel and mask, builds the image-asset table and extracts every compartment's
profile. The results are discarded. It is the target that `run_profiling.sh`
runs under py-spy (CPU) and memray (memory).

While it runs, a thread records the RSS and CPU use of the process once a second
in `--timeline` (a CSV), with a label for the current stage.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import psutil
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "3b.nextflow_production" / "scripts"))

import run_zedprofiler_image_set as runner  # noqa: E402
from build_manifest import resolve_manifest  # noqa: E402

stage = "start"


def record_timeline(path: Path, stop: threading.Event, interval: float) -> None:
    """Write elapsed s, stage, RSS (GB), CPU % and threads every `interval` s."""
    process = psutil.Process()
    process.cpu_percent()  # the first call only sets the start point
    started = time.perf_counter()
    with open(path, "w") as handle:
        handle.write("elapsed_s,stage,rss_gb,cpu_percent,threads\n")
        while not stop.wait(interval):
            handle.write(
                f"{time.perf_counter() - started:.1f},{stage},"
                f"{process.memory_info().rss / 1e9:.3f},"
                f"{process.cpu_percent():.0f},{process.num_threads()}\n"
            )
            handle.flush()


def main() -> int:
    global stage
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default="NF0014_T1")
    parser.add_argument("--well-fov", default="C4-2")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("~/mnt/bandicoot/NF1_organoid_data").expanduser(),
    )
    parser.add_argument("--timeline", type=Path, help="CSV of RSS and CPU over time")
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()

    stop = threading.Event()
    if args.timeline:
        threading.Thread(
            target=record_timeline,
            args=(args.timeline, stop, args.interval),
            daemon=True,
        ).start()

    started = time.perf_counter()
    manifest = resolve_manifest(None, args.patient, args.well_fov, args.source_root)
    zapi = runner.import_zedprofiler()
    print(
        f"zedprofiler {zapi['version']}, image set {manifest['Metadata_Imaging_ImageID']}"
    )

    stage = "load"
    images = {
        channel: tifffile.imread(str(manifest["channel_paths"][channel]))
        for channel in runner.CHANNELS
    }
    masks = {
        compartment: tifffile.imread(str(manifest["mask_paths"][compartment]))
        for compartment in manifest["compartments"]
    }
    alignment = runner.validate_aligned_shapes(images, masks)
    if not alignment["valid"]:
        raise SystemExit(f"Channels and masks are not aligned: {alignment}")
    print(
        f"loaded in {time.perf_counter() - started:.0f} s; image shape {images['DNA'].shape}"
    )

    stage = "image_assets"
    runner.build_image_assets(manifest, images, masks, "resource-profiling", "none")

    for compartment in manifest["compartments"]:
        stage = compartment
        compartment_started = time.perf_counter()
        profiles, validation, timings = runner.extract_compartment_profile(
            zapi=zapi,
            compartment=compartment,
            mask=masks[compartment],
            images=images,
            manifest=manifest,
        )
        print(
            f"{compartment}: {profiles.shape[0]} objects, {profiles.shape[1]} columns, "
            f"valid={validation['valid']}, "
            f"{time.perf_counter() - compartment_started:.0f} s"
        )
        del profiles  # results are not kept

    stage = "done"
    print(f"total {time.perf_counter() - started:.0f} s")
    stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
