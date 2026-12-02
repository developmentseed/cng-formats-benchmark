# HAWK reach GeoParquet prototype

`tools/convert_hawk_reach_export.py` is the first batch converter for the HAWK RiverSP `pxd0` reach exports. DuckDB reads column names from each CSV header, so the converter does not maintain a list for either the October or November observation export. Static reaches become GeoParquet with a Hilbert spatial sort; observations have no geometry and become ordinary Parquet, sorted by `_fuid, _time`. The output has no continent or time partitions yet because the reach observations are too small to fill ~200 MB files after a fine split. This is a read-layout prototype, not a concurrent write path or the final benchmark arm.

Use DuckDB 2.0.0 and its spatial extension. Keep all input and output outside Git:

```bash
uv run --no-project --with duckdb==2.0.0 python \
  tools/convert_hawk_reach_export.py \
  --static /private/path/to/swot_riversp_reach_pxd0.csv \
  --observations /private/path/to/swot_riversp_reach_pxd0_ts.csv \
  --target /private/path/to/existing-output-dir --target-mb 200
```

The target directory must already exist; its `static/` and `observations/` children must not. `--limit 2000` reads only the first 2,000 rows from each CSV for a smoke test. The command prints row counts and file sizes. DuckDB's `FILE_SIZE_BYTES` is a soft target: a row group may make a file larger, and the final file may be smaller. Check each output size against the Datalake tier thresholds. The converter explicitly types `_fuid` as text and `_time` as a timestamp; DuckDB infers other types from the CSV. In a 100-row November smoke run, it inferred `BIGINT` for integer columns and `DOUBLE` for measurements, rather than the SQL schema's `INTEGER` and `FLOAT`. This preserves numeric values but changes Parquet types and may change file sizes. The measurements below were made with the earlier version of the converter, which used SQL-matching types and merged a small final file when possible; rerun the full conversion to measure this simplified version.

DuckDB is the GeoParquet writer for static reaches. A 100-row output has GeoParquet 1.0 `geo` metadata with primary column `geometry` and WKB encoding; GDAL opens it as geospatial Parquet. The metadata omits `crs`, which GeoParquet interprets as longitude/latitude WGS84 (`OGC:CRS84`); confirm that matches the source geometry before publishing. Before delivery, run an independent GeoParquet conformance check on the static files, for example with the [GeoParquet validator](https://github.com/geoparquet/geoparquet-validator). Observation files have no geometry and are ordinary Parquet.

## First measurement

Full October extract, DuckDB 2.0.0, 1 December 2026, 200 MB target:

| Output | Rows | File sizes, decimal MB | Mean, decimal MB |
| --- | ---: | --- | ---: |
| Static GeoParquet | 248,673 | 261.5, 227.7, 259.6, 227.2 | 244.0 |
| Observation Parquet | 36,652,929 | 272.8 | 272.8 |

All four static files have GeoParquet `geo` metadata. A 70,000-row static smoke run and a synthetic nine-column observation smoke run also passed. The 200 MB target is approximate: the output files are 227–273 MB, but none is below the 100 MB Tier 3 threshold. The October observations are only five of the 59 schema columns, so their compressed size does not predict a full-schema dataset.

## November observation export

The full nine-column November observation CSV was downloaded to an ignored local directory and converted on 1 December 2026. For this run, the October static reach CSV was linked beside it; the November static CSV has not been converted. The output had 38,348,571 observation rows in two files of **219.4 and 117.0 MB**. Both clear 100 MB. The row count matches the source inventory, all nine Parquet types match the SQL schema, and neither `_fuid` nor `_time` is null. The four static files remain as listed above, each with GeoParquet `geo` metadata. The result is a size and read-layout baseline, not a full-schema or concurrent-write test.

A read-path smoke query succeeded: select reach identifiers whose static geometry intersects `ST_MakeEnvelope(-5, 45, 5, 50)`, join those identifiers to observations on `_fuid`, and filter `_time >= '2024-01-01' AND _time < '2024-02-01'`. It found 1,373 static reaches and 5,473 observations. Its one-off local timing is not a benchmark result.

## Direct GDAL check, 2 December

GDAL 3.13.1 converted the first 100 rows of the October static reach CSV directly to GeoParquet using `ogr2ogr -f Parquet`, `-oo GEOM_POSSIBLE_NAMES=wkb_geometry`, `-oo KEEP_GEOM_COLUMNS=NO`, `-oo AUTODETECT_TYPE=YES`, `-a_srs OGC:CRS84`, and Parquet options for ZSTD and WKB. The default output guessed `_fuid` and `rch_id_dn` as integers, added a bounding-box column, and used a newer geometry representation. A small `OGR_SCHEMA` override made those two identifiers strings; `GEOMETRY_NAME=geometry`, `USE_PARQUET_GEO_TYPES=NO`, and `WRITE_COVERING_BBOX=NO` gave the intended column layout and WKB encoding. The final 100-row file has GeoParquet 1.1 metadata. Joined on `_fuid`, all 100 GDAL geometries matched the DuckDB output byte for byte.

This is a viable simpler writer for a small static extract. It does not by itself create ~200 MB files or sort the full export spatially; GDAL's bounding-box sort uses temporary storage. Type inference also needs checking against the SQL schema. Test file sizing and the large lake geometry before replacing the current batch path. The observation table has no geometry, so it needs ordinary Parquet rather than a GeoParquet writer.

An additional 100-row run used a GDAL `OGR_SCHEMA` patch to set `_fuid`, `rch_id_up`, and `rch_id_dn` to strings and the five `real` fields to Float32. GDAL inferred the three `integer` fields correctly. This output's eleven attributes matched the static table's SQL types; all 100 geometries still matched the DuckDB output byte for byte. The schema patch is necessary for type fidelity: `AUTODETECT_TYPE=YES` alone is not sufficient.

## Full GDAL run, 2 December

`tools/convert_hawk_reach_gdal.sh` is a separate shell path. It uses two small `OGR_SCHEMA` JSON files to specify all exported SQL types, so it does not depend on CSV type guessing. Given the static CSV, observation CSV, and a new empty target directory, it writes `static-raw.parquet` and `observations-raw.parquet`, then sorted and split files under `static/` and `observations/`. The raw files are retained for verification or retry. The optional fourth argument sets an approximate compressed file target in MB (default 200). The script requires GDAL 3.13 and `jq`. For this machine, GDAL needed `PROJ_DATA=/opt/homebrew/share/proj` to avoid a conflicting QGIS PROJ database.

```bash
bash tools/convert_hawk_reach_gdal.sh \
  /private/path/to/swot_riversp_reach_pxd0.csv \
  /private/path/to/swot_riversp_reach_pxd0_ts.csv \
  /private/path/to/existing-target-dir 200
```

| Output | Rows | File size, decimal MB | Row groups |
| --- | ---: | ---: | ---: |
| Static GeoParquet | 248,673 | 979.9 | 4 |
| Observation Parquet | 38,348,571 | 607.1 | 586 |

All exported column types match the SQL schema. The static file has GeoParquet 1.1 metadata, primary `geometry` with WKB encoding. The observation file has no `geo` metadata, as expected. All 248,673 static geometries match the earlier DuckDB output byte for byte on `_fuid`. Observation `_fuid` and `_time` contain no nulls; the observed `_time` range is 28 March 2023 to 16 November 2026. These checks do not establish independent GeoParquet conformance or prove every other value matches the CSV.

The raw files in the first full GDAL run were one file per table and unsorted. Both exceeded the ~200 MB file target, although both cleared the Datalake's 100 MB Tier 3 threshold. The script now adds sorting and splitting; its full observation sort completed in the later run described below.

## GDAL sort and split check

GDAL 3.13 has `gdal vector sort` and `gdal vector partition`. On the full static reach GeoParquet, a Hilbert sort followed by `--feature-limit 50000` produced five files: 221.3, 176.0, 194.4, 187.5, and 193.1 MB. Their row counts were 50,000 each except the last at 48,673; all 248,673 WKB geometries matched the unsplit file byte for byte. This is near the 200 MB target and every file clears 100 MB. The command used was:

```bash
gdal vector pipeline read static.parquet '!' \
  sort --method hilbert --use-tempfile '!' \
  partition sorted-static --feature-limit 50000 --scheme flat \
  --pattern part_%05d --format Parquet --lco COMPRESSION=ZSTD \
  --lco GEOMETRY_ENCODING=WKB --lco USE_PARQUET_GEO_TYPES=NO \
  --lco WRITE_COVERING_BBOX=NO
```

For observations, a 100-row GDAL pipeline with `sql --sql 'SELECT * FROM observations ORDER BY _fuid, _time' --dialect SQLITE` followed by `partition` produced four files whose combined keys were in the requested order. The full 38.3-million-row sort subsequently completed. GDAL's `--max-file-size` is a heuristic based on uncompressed data, so it cannot guarantee 200 MB compressed files. Measured `--feature-limit` values plus output-size checks are the practical GDAL approach; large or unusually variable geometry can still make a file exceed the target.

The first full run below used fixed limits of 50,000 static rows and 10 million observation rows per file. The script now derives both limits from its optional target MB argument: it reads the raw Parquet byte size and GDAL feature count, rounds the estimated number of files, and divides rows evenly to avoid a small tail. For the existing raw files, a 200 MB target selects five static parts at 49,735 rows each and three observation parts at 12,782,857 rows each. The actual sizes remain approximate because sorting can change compression. The full dataset was run with those calculated limits, as recorded below.

**Full script run, 2 December:** the script completed locally using the October static reach CSV and November observation CSV. Five sorted static GeoParquet parts contain 248,673 rows and measure 221.3, 176.0, 194.4, 187.5, and 193.1 MB. Four observation Parquet parts contain 38,348,571 rows and measure 128.1, 139.4, 124.7, and 106.7 MB. Every part clears the 100 MB Datalake Tier 3 threshold, though the observation parts fall below the approximate 200 MB target. The raw Parquet intermediates are retained in the ignored local output directory. All static geometries match the raw file byte for byte, the exported types match the SQL schema, and there are no null observation keys or times. Across 587 observation row groups, `_fuid` min/max ranges are nondecreasing; the SQL pipeline requests `_fuid, _time` order. This does not independently check every adjacent timestamp within each `_fuid`.

**Parameterized 200 MB run, 2 December:** the revised script completed on the same inputs. The static dataset has five GeoParquet parts of 220.1, 174.9, 192.8, 186.6, and 197.8 MB, with 49,735 rows in each except the last (49,733). The observation dataset has three ordinary Parquet parts of 167.4, 164.7, and 166.9 MB, each with 12,782,857 rows. All files exceed 100 MB. The output types match the SQL schema; every static part has GeoParquet 1.1 metadata; all 248,673 static geometries match the raw GDAL file byte for byte; and observation `_fuid`/`_time` have no nulls. Across 588 observation row groups, `_fuid` ranges are nondecreasing. Three files balance this roughly 499 MB compressed observation dataset better than two files near 250 MB or four near 125 MB. The output remains local and ignored by Git.
