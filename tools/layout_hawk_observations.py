# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb>=1.5"]
# ///
"""Second pass: sort HAWK observation Parquet and write the read layout.

Inputs are the plain Parquet parts from stream_hawk_csv.py. For reaches, use
one unpartitioned output directory. For a lake subset, --month-partition
creates month=YYYY-MM directories. Monthly layout needs scratch space for a
sorted DuckDB table; provide --scratch on the compute node's large disk.

Output and scratch data must stay outside the repository. File and row-group
targets are approximate; inspect the actual Parquet metadata after a run.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path


def sql_string(value: str | Path) -> str:
    """Quote a path for a DuckDB SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def layout(
    source: Path,
    output: Path,
    *,
    target_mb: int = 200,
    row_group_rows: int = 262_144,
    month_partition: bool = False,
    scratch: Path | None = None,
) -> None:
    """Sort by identifier and time, then write bounded Parquet files."""
    import duckdb

    if target_mb < 1 or row_group_rows < 2048:
        raise ValueError("target_mb must be positive; row_group_rows must be >= 2048")
    files = sorted(source.glob("part-*.parquet"))
    if not files:
        raise ValueError(f"No first-pass Parquet parts in {source}")
    if month_partition and scratch is None:
        raise ValueError("--scratch is required for monthly layout")
    output.mkdir(parents=True)
    input_glob = sql_string(source / "part-*.parquet")
    opts = (
        "FORMAT parquet, COMPRESSION zstd, "
        f"ROW_GROUP_SIZE {row_group_rows}, FILE_SIZE_BYTES '{target_mb}MB', "
        "PER_THREAD_OUTPUT false"
    )

    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        db_path = Path(temp) / "layout.duckdb"
        con = duckdb.connect(str(db_path))
        con.execute("SET threads=1")
        con.execute(f"SET temp_directory={sql_string(Path(temp) / 'spill')}")
        try:
            columns = con.execute(
                f"DESCRIBE SELECT * FROM read_parquet({input_glob})"
            ).fetchall()
            names = [row[0] for row in columns]
            if "geometry" in names:
                raise ValueError("This layout pass handles observation attributes only")
            if "_fuid" not in names or "_time" not in names:
                raise ValueError("Observation parts require _fuid and _time")
            if month_partition:
                _layout_months(con, input_glob, output, opts)
            else:
                con.execute(
                    f"COPY (SELECT * FROM read_parquet({input_glob}) "
                    f"ORDER BY _fuid, _time) TO {sql_string(output / 'data')} "
                    f"({opts})"
                )
            count_in = con.execute(
                f"SELECT count(*) FROM read_parquet({input_glob})"
            ).fetchone()[0]
            count_out = con.execute(
                f"SELECT count(*) FROM read_parquet("
                f"{sql_string(output / '**/*.parquet')})"
            ).fetchone()[0]
            if count_in != count_out:
                raise RuntimeError(f"Row count changed: {count_in} -> {count_out}")
            sizes = [p.stat().st_size for p in output.rglob("*.parquet")]
            print(f"{count_out:,} rows, {len(sizes)} files, {sum(sizes):,} bytes")
            print(f"File bytes: min={min(sizes):,}, max={max(sizes):,}")
        finally:
            con.close()


def _layout_months(con, input_glob: str, output: Path, opts: str) -> None:
    """Materialise once in month/key order, then split each month into files."""
    con.execute(
        "CREATE TABLE sorted AS SELECT *, "
        "strftime(_time, '%Y-%m') AS _layout_month "
        f"FROM read_parquet({input_glob}) ORDER BY _layout_month, _fuid, _time"
    )
    months = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT _layout_month FROM sorted ORDER BY 1"
        ).fetchall()
    ]
    if None in months:
        raise ValueError("Null _time cannot be assigned to a month")
    for month in months:
        destination = output / f"month={month}" / "data"
        destination.parent.mkdir()
        con.execute(
            "COPY (SELECT * EXCLUDE (_layout_month) FROM sorted "
            f"WHERE _layout_month={sql_string(month)} "
            f"ORDER BY _fuid, _time) TO {sql_string(destination)} ({opts})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="first-pass part directory")
    parser.add_argument("output", type=Path, help="new final directory")
    parser.add_argument("--target-mb", type=int, default=200)
    parser.add_argument("--row-group-rows", type=int, default=262_144)
    parser.add_argument("--month-partition", action="store_true")
    parser.add_argument("--scratch", type=Path, help="large temporary disk for sorting")
    args = parser.parse_args()
    layout(
        args.source,
        args.output,
        target_mb=args.target_mb,
        row_group_rows=args.row_group_rows,
        month_partition=args.month_partition,
        scratch=args.scratch,
    )


if __name__ == "__main__":
    main()
