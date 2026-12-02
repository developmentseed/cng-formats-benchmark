#!/usr/bin/env bash
# Convert the available reach exports with GDAL, then sort and split them.
# Usage: convert_hawk_reach_gdal.sh STATIC.csv OBSERVATIONS.csv EXISTING_TARGET_DIR [TARGET_MB]
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
  echo "Usage: $0 STATIC.csv OBSERVATIONS.csv EXISTING_TARGET_DIR [TARGET_MB]" >&2
  exit 2
fi

static_csv=$1
observations_csv=$2
target_dir=$3
target_mb=${4:-200}
if [[ ! $target_mb =~ ^[1-9][0-9]*$ ]]; then
  echo "TARGET_MB must be a positive integer" >&2
  exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
static_output=$target_dir/static-raw.parquet
observations_output=$target_dir/observations-raw.parquet
static_parts=$target_dir/static
observations_parts=$target_dir/observations

for input in "$static_csv" "$observations_csv"; do
  if [[ ! -f $input ]]; then
    echo "Missing input CSV: $input" >&2
    exit 1
  fi
done
if [[ ! -d $target_dir ]]; then
  echo "Target directory does not exist: $target_dir" >&2
  exit 1
fi
for output in "$static_output" "$observations_output" "$static_parts" "$observations_parts"; do
  if [[ -e $output ]]; then
    echo "Output already exists: $output" >&2
    exit 1
  fi
done
if ! command -v jq >/dev/null; then
  echo "jq is required to read GDAL's JSON row counts" >&2
  exit 1
fi

rows_per_file() {
  local path=$1 rows bytes target_bytes parts
  rows=$(gdal vector info -f json "$path" | jq -er '.layers[0].featureCount')
  bytes=$(wc -c < "$path")
  target_bytes=$((target_mb * 1000000))
  parts=$(( (bytes + target_bytes / 2) / target_bytes ))
  (( parts >= 1 )) || parts=1
  echo "$(( (rows + parts - 1) / parts ))"
}

echo "Converting static reaches to $static_output"

ogr2ogr -f Parquet "$static_output" "$static_csv" \
  -oo GEOM_POSSIBLE_NAMES=wkb_geometry \
  -oo KEEP_GEOM_COLUMNS=NO \
  -oo OGR_SCHEMA="$script_dir/hawk-reach-static-schema.json" \
  -a_srs OGC:CRS84 \
  -lco COMPRESSION=ZSTD -lco GEOMETRY_ENCODING=WKB \
  -lco GEOMETRY_NAME=geometry -lco USE_PARQUET_GEO_TYPES=NO \
  -lco WRITE_COVERING_BBOX=NO

echo "Converting reach observations to $observations_output"
ogr2ogr -f Parquet "$observations_output" "$observations_csv" \
  -oo OGR_SCHEMA="$script_dir/hawk-reach-observations-schema.json" \
  -lco COMPRESSION=ZSTD

echo "Sorting and splitting static reaches into $static_parts"
static_rows_per_file=$(rows_per_file "$static_output")
echo "Static target: ${target_mb} MB; ${static_rows_per_file} rows per file"
gdal vector pipeline read "$static_output" '!' \
  sort --method hilbert --use-tempfile '!' \
  partition "$static_parts" --feature-limit "$static_rows_per_file" --scheme flat \
  --pattern part_%05d --format Parquet --lco COMPRESSION=ZSTD \
  --lco GEOMETRY_ENCODING=WKB --lco USE_PARQUET_GEO_TYPES=NO \
  --lco WRITE_COVERING_BBOX=NO

echo "Sorting and splitting reach observations into $observations_parts"
observations_rows_per_file=$(rows_per_file "$observations_output")
echo "Observation target: ${target_mb} MB; ${observations_rows_per_file} rows per file"
gdal vector pipeline read "$observations_output" '!' \
  sql --sql 'SELECT * FROM "observations-raw" ORDER BY _fuid, _time' \
  --dialect SQLITE '!' \
  partition "$observations_parts" --feature-limit "$observations_rows_per_file" --scheme flat \
  --pattern part_%05d --format Parquet --lco COMPRESSION=ZSTD

echo "Conversion complete: $target_dir"
