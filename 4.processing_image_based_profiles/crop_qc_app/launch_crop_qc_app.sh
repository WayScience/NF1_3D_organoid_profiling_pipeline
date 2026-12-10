#!/bin/bash
# Start the crop QC app. The first start also makes the UMAP and PCA table.
#   ./launch_crop_qc_app.sh [--refresh] [--refit] [--port 5050] [--no-browser] [--data-dir DIR] [--labels FILE]
set -euo pipefail

app_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# a small separate environment: the pipeline .venv has no flask, plotly or umap
run=(uv run --no-project --python 3.12 --with-requirements "$app_dir/requirements.txt" python -u)

refresh=false
app_args=()
prepare_args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --refresh) refresh=true ;;
        --refit)
            refresh=true
            prepare_args+=("$1")
            ;;
        --data-dir)
            app_args+=("$1" "$2")
            prepare_args+=("$1" "$2")
            shift
            ;;
        *) app_args+=("$1") ;;
    esac
    shift
done

if $refresh || [ ! -f "$app_dir/../data/crop_qc/cache/cells.parquet" ]; then
    "${run[@]}" "$app_dir/src/prepare_cells.py" "${prepare_args[@]}"
fi
# copy crops saved since the last start into the image database (fast when there are none)
"${run[@]}" "$app_dir/src/image_db.py"
exec "${run[@]}" "$app_dir/src/app.py" "${app_args[@]}"
