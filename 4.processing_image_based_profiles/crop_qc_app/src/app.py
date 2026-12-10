"""Local app to look at single-cell crops and add manual QC labels."""

import argparse
import json
import pathlib
import threading
import webbrowser

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from paths import (
    CELLS_PATH,
    CROPS_DIR,
    EMBEDDING_SETS_PATH,
    LABELS_PATH,
    SOURCES_PATH,
    default_data_dir,
)

from crops import CropStore, render  # isort: skip (needs paths)
from labels import LABELS, LabelStore  # isort: skip
from prepare_cells import find_profiles, source_state  # isort: skip
from embedding_sets import describe_set, set_names  # isort: skip

from image_analysis_3D.file_utils.qc_flags import QC_FILTERS  # isort: skip

# columns saved with every label
LABEL_COLUMNS = [
    "cell_key",
    "Metadata_patient",
    "Metadata_Experiment_WellFOV",
    "Metadata_Object_ObjectID",
    "Metadata_Experiment_Treatment",
    *QC_FILTERS,
]


def untested_filters(cells: pd.DataFrame) -> list[str]:
    """One warning for each QC filter that did not run for some patients."""
    warnings = []
    n_patients = cells["Metadata_patient"].nunique()
    for flag, name in QC_FILTERS.items():
        patients = sorted(cells.loc[cells[flag].isna(), "Metadata_patient"].unique())
        if patients:
            who = "any patient" if len(patients) == n_patients else ", ".join(patients)
            warnings.append(
                f'The filter "{name}" did not run for {who}, so "passed" does not include it. '
                "Run 7a, then start the app with --refresh."
            )
    return warnings


def create_app(
    cells: pd.DataFrame,
    crops: CropStore,
    labels: LabelStore,
    warnings: list[str] | None = None,
    embedding_sets: pd.DataFrame | None = None,
) -> Flask:
    app = Flask(__name__)
    by_key = cells.set_index("cell_key", drop=False)
    sets = {}
    if embedding_sets is not None:
        position = pd.Series(range(len(cells)), index=cells["cell_key"])
        for name in set_names():
            rows = embedding_sets[embedding_sets["set"] == name]
            rows = rows[rows["cell_key"].isin(position.index)]
            if len(rows):
                sets[name] = (position[rows["cell_key"]].to_numpy(), rows)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/plotly.js")
    def plotly_js():
        from plotly.offline import get_plotlyjs

        return Response(
            get_plotlyjs(),
            mimetype="text/javascript",
            headers={"Cache-Control": "max-age=86400"},
        )

    @app.get("/api/cells")
    def get_cells():
        flags = cells[list(QC_FILTERS)].rename(columns=QC_FILTERS)
        flags = flags.fillna(False).astype(bool)
        return jsonify(
            {
                "key": cells["cell_key"].tolist(),
                "patient": cells["Metadata_patient"].tolist(),
                "well_fov": cells["Metadata_Experiment_WellFOV"].astype(str).tolist(),
                "object_id": cells["Metadata_Object_ObjectID"].tolist(),
                "treatment": cells["Metadata_Experiment_Treatment"]
                .astype(str)
                .tolist(),
                "tumor_type": cells["Metadata_Biology_TumorType"].astype(str).tolist(),
                "qc": cells["qc_result"].tolist(),
                "flags": [
                    [name for name, on in zip(flags.columns, row) if on]
                    for row in flags.to_numpy()
                ],
                "um_per_pixel": cells["Metadata_Microscopy_XResolutionUm"]
                .astype(object)
                .where(cells["Metadata_Microscopy_XResolutionUm"].notna(), None)
                .tolist(),
                "umap": cells[["UMAP1", "UMAP2"]].round(4).T.to_numpy().tolist(),
                "pca": cells[["PC1", "PC2"]].round(4).T.to_numpy().tolist(),
                "pca_variance": cells[["PC1_variance", "PC2_variance"]]
                .iloc[0]
                .tolist(),
                "warnings": warnings or [],
                "embedding_sets": [
                    {"name": name, "label": describe_set(name), "n": len(rows)}
                    for name, (_, rows) in sets.items()
                ],
            }
        )

    @app.get("/api/embedding")
    def get_embedding():
        """Coordinates of one set, in the order of /api/cells; null for cells not in the set."""
        name = request.args.get("set", "")
        if name not in sets:
            return jsonify(
                {"error": f"Unknown embedding {name!r}. Reload the page."}
            ), 404
        index, rows = sets[name]

        def column(name):
            values = [None] * len(cells)
            for i, v in zip(index, rows[name].round(4).tolist()):
                values[i] = v
            return values

        return jsonify(
            {
                "umap": [column("UMAP1"), column("UMAP2")],
                "pca": [column("PC1"), column("PC2")],
                "pca_variance": rows[["PC1_variance", "PC2_variance"]].iloc[0].tolist(),
            }
        )

    @app.get("/api/crop")
    def get_crop():
        key = request.args.get("key", "")
        if key not in by_key.index:
            return jsonify({"error": "Unknown cell. Reload the page."}), 404
        try:
            image = render(crops.get(key))
        except Exception as error:
            app.logger.exception("Could not read the crop of %s", key)
            return jsonify({"error": f"Could not read the crop: {error}"}), 500
        if request.args.get("cache_fov") == "1":
            crops.cache_fov(key)
        return jsonify(image)

    @app.get("/api/fov")
    def get_fov():
        key = request.args.get("key", "")
        if key not in by_key.index:
            return jsonify({"error": "Unknown cell. Reload the page."}), 404
        try:
            return jsonify(crops.fov_mip(key))
        except Exception as error:
            app.logger.exception("Could not read the FOV of %s", key)
            return jsonify({"error": f"Could not read the FOV: {error}"}), 500

    @app.get("/api/labels")
    def get_labels():
        return jsonify(labels.for_annotator(request.args.get("annotator", "").strip()))

    @app.post("/api/label")
    def set_label():
        data = request.get_json()
        key, label = data.get("key"), data.get("label")
        annotator = str(data.get("annotator") or "").strip()
        if key not in by_key.index:
            return jsonify({"error": "Unknown cell. Reload the page."}), 404
        if not annotator:
            return jsonify({"error": "Enter your name first."}), 400
        if label is not None and label not in LABELS:
            return jsonify({"error": f"Label must be one of {LABELS}."}), 400
        try:
            labels.set(
                by_key.loc[key, LABEL_COLUMNS].to_dict(),
                annotator,
                label,
                str(data.get("note") or "").strip(),
            )
        except Exception as error:
            app.logger.exception("Could not save the label of %s", key)
            return jsonify({"error": f"The label was not saved: {error}"}), 500
        return jsonify({"ok": True})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=default_data_dir())
    parser.add_argument("--labels", type=pathlib.Path, default=LABELS_PATH)
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    cells = pd.read_parquet(CELLS_PATH)
    labels = LabelStore(args.labels)
    # a filter that was added to qc_flags.py after the table was made
    for flag in set(QC_FILTERS) - set(cells.columns):
        cells[flag] = pd.array([pd.NA] * len(cells), dtype="boolean")
    warnings = untested_filters(cells)
    sources = json.loads(SOURCES_PATH.read_text())
    if source_state(find_profiles(args.data_dir)) != sources:
        warnings.append(
            "The 7a profiles changed after this table was made. "
            "Start the app with --refresh to update it."
        )
    if n_unmatched := labels.unmatched(cells["cell_key"]):
        warnings.append(
            f"{n_unmatched} labeled cells are not in the current profiles. "
            "Their labels stay in the file."
        )
    for warning in warnings:
        print(f"WARNING: {warning}")

    embedding_sets = (
        pd.read_parquet(EMBEDDING_SETS_PATH) if EMBEDDING_SETS_PATH.exists() else None
    )
    app = create_app(
        cells,
        CropStore(cells, args.data_dir, CROPS_DIR),
        labels,
        warnings,
        embedding_sets,
    )
    url = f"http://127.0.0.1:{args.port}"
    print(f"{len(cells)} cells. Labels: {args.labels}\nOpen {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    # only this computer can connect
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
