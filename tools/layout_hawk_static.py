"""Second pass for HAWK static geometry: Hilbert sort and GeoParquet files.

Reads the GeoParquet parts from stream_hawk_csv.py. Requires GDAL 3.13 with
the Parquet driver. Keep input, output and GDAL scratch files outside Git.
The default 50,000 reaches per file approximates the 200 MB target measured
on the October reach export; inspect actual sizes after the November run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def feature_count(path: Path, env: dict[str, str]) -> int:
    """Read the feature count from GDAL's Parquet metadata."""
    result = subprocess.run(
        ["gdal", "vector", "info", "-f", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(result.stdout)["layers"][0]["featureCount"]


def layout(
    source: Path,
    output: Path,
    *,
    feature_limit: int = 50_000,
    row_group_rows: int = 20_000,
    scratch: Path | None = None,
    covering_bbox: bool = False,
) -> None:
    """Sort first-pass geometry spatially, split, and verify row counts."""
    if feature_limit < 1 or row_group_rows < 1:
        raise ValueError("feature_limit and row_group_rows must be positive")
    if shutil.which("gdal") is None:
        raise RuntimeError("GDAL 3.13 with the Parquet driver is required")
    files = sorted(source.glob("part-*.parquet"))
    if not files:
        raise ValueError(f"No first-pass GeoParquet parts in {source}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
        env["CPL_TMPDIR"] = str(scratch.resolve())
        env["TMPDIR"] = str(scratch.resolve())

    command = [
        "gdal",
        "vector",
        "pipeline",
        "concat",
        "--mode",
        "single",
        *(str(path) for path in files),
        "!",
        "sort",
        "--method",
        "hilbert",
        "--use-tempfile",
        "!",
        "partition",
        str(output),
        "--feature-limit",
        str(feature_limit),
        "--scheme",
        "flat",
        "--pattern",
        "part_%05d",
        "--format",
        "Parquet",
        "--lco",
        "COMPRESSION=ZSTD",
        "--lco",
        "GEOMETRY_ENCODING=WKB",
        "--lco",
        "USE_PARQUET_GEO_TYPES=NO",
        "--lco",
        f"WRITE_COVERING_BBOX={'YES' if covering_bbox else 'NO'}",
        "--lco",
        f"ROW_GROUP_SIZE={row_group_rows}",
    ]
    subprocess.run(command, check=True, env=env)
    written = sorted(output.glob("*.parquet"))
    if not written:
        raise RuntimeError("GDAL produced no Parquet files")
    count_in = sum(feature_count(path, env) for path in files)
    count_out = sum(feature_count(path, env) for path in written)
    if count_in != count_out:
        raise RuntimeError(f"Feature count changed: {count_in} -> {count_out}")
    sizes = [path.stat().st_size for path in written]
    print(f"{count_out:,} features, {len(written)} files, {sum(sizes):,} bytes")
    print(f"File bytes: min={min(sizes):,}, max={max(sizes):,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="first-pass GeoParquet directory")
    parser.add_argument("output", type=Path, help="new sorted GeoParquet directory")
    parser.add_argument("--feature-limit", type=int, default=50_000)
    parser.add_argument("--row-group-rows", type=int, default=20_000)
    parser.add_argument("--scratch", type=Path, help="temporary disk for GDAL sort")
    parser.add_argument("--covering-bbox", action="store_true")
    args = parser.parse_args()
    layout(
        args.source,
        args.output,
        feature_limit=args.feature_limit,
        row_group_rows=args.row_group_rows,
        scratch=args.scratch,
        covering_bbox=args.covering_bbox,
    )


if __name__ == "__main__":
    main()
