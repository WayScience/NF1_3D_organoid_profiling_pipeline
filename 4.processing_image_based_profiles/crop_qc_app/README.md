# Crop QC app

A local web app to check the single-cell QC of step 7a by eye, and to save manual QC labels.
Click a cell in the UMAP or PCA to open its max-projection crop, then label it pass, fail or unsure.

The labels are only recorded. No pipeline step reads them.

## Start

With [just](https://just.systems):

```bash
cd 4.processing_image_based_profiles/crop_qc_app
just crop-qc                # start the app
just crop-qc --port 5051    # options go after the recipe name
just crop-qc-refresh        # after you run 7a
just all                    # test, refresh, then start the app
```

Without just:

```bash
./4.processing_image_based_profiles/crop_qc_app/launch_crop_qc_app.sh
```

The app opens at `http://127.0.0.1:5050`. Only your computer can connect to it.
`uv` makes a small separate environment from `requirements.txt`; the pipeline `.venv` does not change.

The first start reads the profiles of all patients and fits the UMAP and PCA, which takes several minutes.

| Option           | Use                                                                  |
| ---------------- | -------------------------------------------------------------------- |
| `--refresh`      | Read the profiles again. Use it after you run 7a.                    |
| `--refit`        | The same, and fit the UMAP and PCA again.                            |
| `--port 5051`    | Use another port.                                                    |
| `--no-browser`   | Do not open the browser.                                             |
| `--data-dir DIR` | Folder with the patient folders. The default is the bandicoot mount. |
| `--labels FILE`  | Save the labels to another file.                                     |

## Label cells

1. Enter your name. Each annotator has separate labels.
2. Set the filters. All cells are shown at the start, passed and failed.
3. Click a point, or use **Next**.
4. Press `P` (pass), `F` (fail) or `U` (unsure). The app saves the label and opens the next cell.

The arrow keys go to the previous and next cell, and `O` shows or hides the outlines.

- For labels to train a QC model, use the **random** order and **Hide automatic QC result**. The labels
  then do not depend on what 7a decided, or on where the cell is in the UMAP.
- The contrast is set for each crop, so a dim object can look bright. The intensity range is below each channel.

## Crops

A crop has the DNA and AGP channels and the cell and nucleus masks, as in the 7b montages (`crop_utils.py`).
Crops are read on demand and saved on the local disk. The first crop of a FOV took 13 to 18 seconds from
bandicoot; the app then saves the other crops of that FOV in the background.

A new segmentation gives new bounding boxes, so old crops and labels are not used for the new objects.
If the **images** change but the masks do not, delete `data/crop_qc/cache/crops/`.

## Files

In `4.processing_image_based_profiles/data/crop_qc/`:

| File                            | Content                                           | In git |
| ------------------------------- | ------------------------------------------------- | ------ |
| `manual_crop_qc_labels.parquet` | The labels: one row per cell and annotator        | yes    |
| `cache/`                        | UMAP and PCA table, and crops. Can be made again. | no     |

Each label has `manual_qc`, `note`, `annotator`, `timestamp`, the automatic QC flags at that time, and the
keys to join it to `sc_flagged_outliers.parquet`: the patient, `Metadata_Experiment_WellFOV` and
`Metadata_Object_ObjectID`. After a new segmentation, object IDs can change: compare `cell_key` too.

## Use the UMAP and PCA in a notebook

The coordinates are in `4.processing_image_based_profiles/data/embeddings/` (not in git):

| File                        | Content                                      | Made by        |
| --------------------------- | -------------------------------------------- | -------------- |
| `umap_all_cells.parquet`    | UMAP of all cells, passed and failed         | 7b or this app |
| `umap_passed_cells.parquet` | UMAP of the cells that pass QC               | 7b             |
| `pca_all_cells.parquet`     | PC1 and PC2 of all cells, and their variance | this app       |

```python
umap_df = pd.read_parquet(
    root_dir
    / "4.processing_image_based_profiles/data/embeddings/umap_all_cells.parquet"
)
```

Merge on `Metadata_patient`, `Metadata_Experiment_WellFOV` and `Metadata_Object_ObjectID`.
The files are fitted again only when the cells or features change. New QC flags alone do not change `umap_all_cells`.

## Cells

The cells, features and UMAP settings are the same as in `7b.qc_summary_all_patients`: all patients pooled,
features before normalization. Differences between patients include batch effects. NF0037_T1_CQ1 is excluded.

The QC filters come from `qc_flags.py`. If 7a did not run a filter for a patient, the app shows a warning, and the
flag is missing (not False) in the label file.

## Test

```bash
just crop-qc-test
```
