#!/usr/bin/env bash
# Open the HAWK QGIS project from private Scaleway GeoParquet.
# Pass --refresh to rebuild, or new lake and reach S3 prefixes if objects move.
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
qgis_app="${HAWK_QGIS_APP:-/Applications/QGIS.app}"
project="$repo_root/data/qgis/hawk-lakes-streams-s3.qgz"

export AWS_PROFILE="${AWS_PROFILE:-cnes-scw}"
export AWS_DEFAULT_REGION=fr-par
export AWS_S3_ENDPOINT=s3.fr-par.scw.cloud
export AWS_VIRTUAL_HOSTING=FALSE
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR
export PROJ_DATA="$qgis_app/Contents/Resources/qgis/proj"
export PROJ_LIB="$PROJ_DATA"
export QGIS_PREFIX_PATH="$qgis_app/Contents/MacOS"

refresh=false
if [[ "${1:-}" == "--refresh" ]]; then
  refresh=true
  shift
fi

if [[ ! -f "$project" || "$refresh" == true || $# -gt 0 ]]; then
  args=(--remote --output "$project")
  if [[ -n "${1:-}" ]]; then
    args+=(--lake-prefix "$1")
  fi
  if [[ -n "${2:-}" ]]; then
    args+=(--stream-prefix "$2")
  fi
  QT_QPA_PLATFORM=offscreen "$qgis_app/Contents/MacOS/python" \
    "$repo_root/tools/build_hawk_qgis_project.py" "${args[@]}"
fi
exec "$qgis_app/Contents/MacOS/QGIS" "$project"
