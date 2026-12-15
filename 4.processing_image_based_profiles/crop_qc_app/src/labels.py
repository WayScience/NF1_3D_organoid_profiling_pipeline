"""Manual QC labels, saved to one parquet file.

One row per cell and annotator; a new label replaces the old one. Every row has the
metadata and the automatic QC flags of the cell at the time of the label, so the file can be
joined to the profiles to train or test a QC model.
"""

import pathlib
import threading

import pandas as pd

LABELS = ("pass", "fail", "unsure")


class LabelStore:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self._lock = threading.Lock()
        self._rows: dict[tuple[str, str], dict] = {}
        if self.path.exists():
            # an unreadable file must stop the app: a new file would replace the old labels
            for row in pd.read_parquet(self.path).to_dict("records"):
                self._rows[(row["cell_key"], row["annotator"])] = row

    def for_annotator(self, annotator: str) -> dict[str, dict]:
        with self._lock:
            return {
                key: {"label": row["manual_qc"], "note": row["note"]}
                for (key, name), row in self._rows.items()
                if name == annotator
            }

    def unmatched(self, cell_keys) -> int:
        """Labels of cells that are not in the current profiles (they stay in the file)."""
        with self._lock:
            return len({key for key, _ in self._rows} - set(cell_keys))

    def set(self, cell: dict, annotator: str, label: str | None, note: str) -> None:
        """Save a label, or remove it when ``label`` is None."""
        if label is not None and label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        with self._lock:
            rows = dict(self._rows)
            key = (cell["cell_key"], annotator)
            if label is None:
                rows.pop(key, None)
            else:
                rows[key] = {
                    **cell,
                    "annotator": annotator,
                    "manual_qc": label,
                    "note": note,
                    "timestamp": pd.Timestamp.now(tz="UTC"),
                }
            self._write(rows)
            # only after the write, so the app never shows a label that is not on disk
            self._rows = rows

    def _write(self, rows: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not rows:
            self.path.unlink(missing_ok=True)
            return
        temporary = self.path.with_suffix(".tmp")
        table = pd.DataFrame(list(rows.values()))
        # nullable: a flag is missing when its filter did not run for the patient
        flags = [c for c in table.columns if c.startswith("Metadata_cqc_")]
        table = table.astype({c: "boolean" for c in flags})
        table.to_parquet(temporary, index=False)
        temporary.replace(self.path)
