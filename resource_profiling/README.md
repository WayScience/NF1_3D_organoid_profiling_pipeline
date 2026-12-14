# Resource profiling

Measures CPU and memory of a full ZEDProfiler featurization of one image set, down to C functions.
The default image set is NF0014_T1 `C4-2`.

`profile_image_set.py` does the same work as `main()` in `3b.nextflow_production/scripts/run_zedprofiler_image_set.py`:
it loads all channels and masks, builds the image-asset table and extracts the profile of every compartment.
It writes no features.

## Input size

The default image set (NF0014_T1 `C4-2`) has these files:

- Shape: (33, 1537, 1540) as (Z, Y, X), for every channel and mask
- Data type: uint16, uncompressed TIFF
- File size: ~156 MB per file
- Total loaded: ~1.25 GB (4 channels and 4 masks)

The number of z-slices varies by image set, and file size scales with it (~4.7 MB per slice).
For example, NF0014_T1 stacks range from 7 to 65 slices (~33-308 MB per file).
Compare results between image sets with this in mind.

## Run

```bash
bash resource_profiling/run_profiling.sh [patient] [well_fov]
```

The script runs the image set two times, because each profiler slows the program down and changes the other's results:

1. **CPU:** `py-spy record --native` samples every thread 100 times a second, including C frames (NumPy, SciPy, scikit-image).
2. **Memory:** `memray run --native` records every allocation with its C and Python stack.

py-spy and memray are added for the run with `uv run --with`, so the project environment does not change.

## Outputs

`results/<date>_<time>_<patient>_<well_fov>/`:

| File                                      | Contents                                                                                      |
| ----------------------------------------- | --------------------------------------------------------------------------------------------- |
| `summary.md`                              | time, peak RSS and CPU per stage; top C frames and Python functions by CPU; memray statistics |
| `cpu.collapsed`                           | py-spy stacks (collapsed format); open in <https://www.speedscope.app> for a flame graph      |
| `memory_flamegraph.html`                  | memray flame graph of the allocations at peak memory                                          |
| `memray_stats.txt`, `memray_summary.txt`  | largest allocators and allocation counts                                                      |
| `timeline_cpu.csv`, `timeline_memory.csv` | RSS, CPU % and threads once a second, with the stage                                          |
| `memory.bin`                              | raw memray capture (large; not tracked by git)                                                |

The memory run is slower than the CPU run. Use the CPU run for times.
