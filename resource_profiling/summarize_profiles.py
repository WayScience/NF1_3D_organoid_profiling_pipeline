#!/usr/bin/env python3
"""Summarize a profiling run made by `run_profiling.sh`.

Reads from the run folder:
- `cpu.collapsed`: py-spy samples with native (C) frames, one stack per line
- `timeline_cpu.csv` and `timeline_memory.csv`: RSS and CPU over time
- `memray_stats.txt`: memray's own allocation statistics

Writes `summary.md` in the same folder.
"""

from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

import pandas as pd

TOP = 25


def frame_name(frame: str) -> str:
    """'func (file.py:12)' -> 'func (file.py)'; C frames keep their library."""
    name = re.sub(r":\d+\)$", ")", frame.strip())
    return re.sub(r"\((?:.*/)?([^/()]+)\)$", r"(\1)", name)


def is_python(frame: str) -> bool:
    return ".py" in frame


def cpu_tables(path: Path) -> tuple[int, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Self time of every frame, self time of C frames and total time of Python functions."""
    self_all = collections.Counter()
    self_c = collections.Counter()
    total_py = collections.Counter()
    n = 0
    for line in path.read_text().splitlines():
        stack, _, count = line.rpartition(" ")
        count = int(count)
        frames = [frame_name(f) for f in stack.split(";")]
        frames = [f for f in frames if not f.startswith(("process ", "thread "))]
        if not frames:
            continue
        n += count
        self_all[frames[-1]] += count
        if not is_python(frames[-1]):
            self_c[frames[-1]] += count
        for name in set(f for f in frames if is_python(f)):
            total_py[name] += count

    def table(counter: collections.Counter, column: str) -> pd.DataFrame:
        rows = [
            (name, count, 100 * count / n) for name, count in counter.most_common(TOP)
        ]
        return pd.DataFrame(rows, columns=["frame", "samples", column]).round(1)

    return (
        n,
        table(self_all, "% self"),
        table(self_c, "% self"),
        table(total_py, "% total"),
    )


def stages(path: Path) -> pd.DataFrame:
    timeline = pd.read_csv(path)
    return (
        timeline.groupby("stage", sort=False)
        .agg(
            seconds=("elapsed_s", lambda s: s.max() - s.min()),
            peak_rss_gb=("rss_gb", "max"),
            mean_cpu_percent=("cpu_percent", "mean"),
            max_threads=("threads", "max"),
        )
        .round(1)
        .reset_index()
    )


def main() -> int:
    run_dir = Path(sys.argv[1])
    out = [f"# ZEDProfiler resource profile: {run_dir.name}\n"]
    out.append((run_dir / "run_info.txt").read_text())

    for name, title in [
        ("timeline_cpu.csv", "Stages (CPU run: py-spy)"),
        ("timeline_memory.csv", "Stages (memory run: memray adds time)"),
    ]:
        if (run_dir / name).exists():
            out += [f"\n## {title}\n", stages(run_dir / name).to_markdown(index=False)]

    if (run_dir / "cpu.collapsed").exists():
        n, self_all, self_c, total_py = cpu_tables(run_dir / "cpu.collapsed")
        out.append(f"\n## CPU (py-spy --native, {n} samples, all threads)\n")
        out += ["\n### Self time, any frame\n", self_all.to_markdown(index=False)]
        out += [
            "\n### Self time, C/native frames only\n",
            self_c.to_markdown(index=False),
        ]
        out += [
            "\n### Total time, Python functions\n",
            total_py.to_markdown(index=False),
        ]

    if (run_dir / "memray_stats.txt").exists():
        out += [
            "\n## Memory (memray --native)\n",
            "```",
            (run_dir / "memray_stats.txt").read_text(),
            "```",
        ]

    (run_dir / "summary.md").write_text("\n".join(out) + "\n")
    print(run_dir / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
