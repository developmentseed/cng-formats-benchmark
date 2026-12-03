"""Prototype HAWK reach CSV conversion for the December GeoParquet review.

The static reach table has geometry and becomes GeoParquet. Its observation
rows have no geometry, so they become ordinary Parquet. Both are sorted and
split into files near the requested byte target. This is a batch conversion,
not a concurrent writer or correction workflow. Keep CNES data outside Git.

Run with a Python environment containing DuckDB and its spatial extension::

    python tools/convert_hawk_reach_export.py --static STATIC.csv \
      --observations OBSERVATIONS.csv --target TARGET_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def _literal(path: Path) -> str:
    """Quote a local path as a DuckDB SQL string literal."""
    return "'" + str(path).replace("'", "''") + "'"


def _files(directory: Path) -> list[Path]:
    """Return COPY's generated files in numeric order."""
    return sorted(directory.glob("data_*.parquet"), key=lambda path: int(path.stem[5:]))


def convert(
    static_path: Path,
    observations_path: Path,
    target_dir: Path,
    *,
    target_mb: int = 200,
    limit: int | None = None,
) -> None:
    """Convert the reach exports to size-targeted static and observation files."""
    if target_mb <= 0 or limit is not None and limit <= 0:
        raise SystemExit("--target-mb and --limit must be positive")
    static_path = static_path.expanduser().resolve(strict=True)
    observations_path = observations_path.expanduser().resolve(strict=True)
    target_dir = target_dir.expanduser().resolve(strict=True)
    outputs = {
        "static": target_dir / "static",
        "observations": target_dir / "observations",
    }

    con = duckdb.connect()
    con.execute("LOAD spatial")
    con.execute("SET threads = 1")  # Preserve the sort order across file boundaries.
    static_source = (
        f"read_csv({_literal(static_path)}, "
        "types={'_fuid': 'VARCHAR', 'wkb_geometry': 'VARCHAR'})"
    )
    if limit is not None:
        static_source = f"(SELECT * FROM {static_source} LIMIT {limit})"
    size = f"'{target_mb}MB'"
    con.execute(
        f"""
        COPY (
          SELECT * EXCLUDE (wkb_geometry),
                 ST_GeomFromHEXEWKB(wkb_geometry) AS geometry
          FROM {static_source}
          ORDER BY ST_Hilbert(
            geometry,
            {{'min_x': -180, 'min_y': -90, 'max_x': 180, 'max_y': 90}}::BOX_2D
          ), _fuid
        ) TO {_literal(outputs['static'])}
        (FORMAT parquet, COMPRESSION zstd, FILE_SIZE_BYTES {size},
         ROW_GROUP_SIZE 20000)
        """
    )
    observation_source = (
        f"read_csv({_literal(observations_path)}, "
        "types={'_fuid': 'VARCHAR', '_time': 'TIMESTAMP'})"
    )
    if limit is not None:
        observation_source = f"(SELECT * FROM {observation_source} LIMIT {limit})"
    con.execute(
        f"""
        COPY (
          SELECT * FROM {observation_source}
          ORDER BY _fuid, _time
        ) TO {_literal(outputs['observations'])}
        (FORMAT parquet, COMPRESSION zstd, FILE_SIZE_BYTES {size},
         ROW_GROUP_SIZE 5000000)
        """
    )
    print(f"DuckDB {duckdb.__version__}; target {target_mb} MB/file")
    for name, directory in outputs.items():
        files = _files(directory)
        sizes = [path.stat().st_size for path in files]
        count = con.execute(
            f"SELECT count(*) FROM read_parquet({_literal(directory / '*.parquet')})"
        ).fetchone()[0]
        print(f"{name}: {count:,} rows, {len(files)} files, sizes={sizes} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", required=True, type=Path, help="Static reach CSV")
    parser.add_argument(
        "--observations", required=True, type=Path, help="Reach observation CSV"
    )
    parser.add_argument(
        "--target", required=True, type=Path, help="Existing target directory"
    )
    parser.add_argument("--target-mb", type=int, default=200)
    parser.add_argument("--limit", type=int, help="Rows from each CSV for a smoke test")
    args = parser.parse_args()
    convert(
        args.static,
        args.observations,
        args.target,
        target_mb=args.target_mb,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
