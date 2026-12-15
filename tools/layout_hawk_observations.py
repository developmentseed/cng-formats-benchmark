# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb>=1.5"]
# ///
"""Second pass: sort HAWK observation Parquet and write the read layout.

Inputs are the plain Parquet parts from stream_hawk_csv.py. For reaches, use
one unpartitioned output directory. For a lake subset, choose month or quarter
partitions based on measured output file sizes. Partitioned layout needs
scratch space for a sorted DuckDB table; provide --scratch on a large disk.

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
    quarter_partition: bool = False,
    scratch: Path | None = None,
) -> None:
    """Sort by identifier and time, then write bounded Parquet files."""
    import duckdb

    if target_mb < 1 or row_group_rows < 2048:
        raise ValueError("target_mb must be positive; row_group_rows must be >= 2048")
    files = sorted(source.glob("part-*.parquet"))
    if not files:
        raise ValueError(f"No first-pass Parquet parts in {source}")
    if month_partition and quarter_partition:
        raise ValueError("Choose month or quarter partitioning, not both")
    if (month_partition or quarter_partition) and scratch is None:
        raise ValueError("--scratch is required for partitioned layout")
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
            if month_partition or quarter_partition:
                _layout_periods(
                    con,
                    input_glob,
                    output,
                    opts,
                    period="month" if month_partition else "quarter",
                )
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


def _layout_periods(
    con, input_glob: str, output: Path, opts: str, *, period: str
) -> None:
    """Materialise once in period/key order, then split each period."""
    expression = (
        "strftime(_time, '%Y-%m')"
        if period == "month"
        else "strftime(_time, '%Y') || '-Q' || quarter(_time)::VARCHAR"
    )
    con.execute(
        "CREATE TABLE sorted AS SELECT *, "
        f"{expression} AS _layout_period "
        f"FROM read_parquet({input_glob}) ORDER BY _layout_period, _fuid, _time"
    )
    periods = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT _layout_period FROM sorted ORDER BY 1"
        ).fetchall()
    ]
    if None in periods:
        raise ValueError("Null _time cannot be assigned to a period")
    for value in periods:
        destination = output / f"{period}={value}" / "data"
        destination.parent.mkdir()
        con.execute(
            "COPY (SELECT * EXCLUDE (_layout_period) FROM sorted "
            f"WHERE _layout_period={sql_string(value)} "
            f"ORDER BY _fuid, _time) TO {sql_string(destination)} ({opts})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="first-pass part directory")
    parser.add_argument("output", type=Path, help="new final directory")
    parser.add_argument("--target-mb", type=int, default=200)
    parser.add_argument("--row-group-rows", type=int, default=262_144)
    partition = parser.add_mutually_exclusive_group()
    partition.add_argument("--month-partition", action="store_true")
    partition.add_argument("--quarter-partition", action="store_true")
    parser.add_argument("--scratch", type=Path, help="large temporary disk for sorting")
    args = parser.parse_args()
    layout(
        args.source,
        args.output,
        target_mb=args.target_mb,
        row_group_rows=args.row_group_rows,
        month_partition=args.month_partition,
        quarter_partition=args.quarter_partition,
        scratch=args.scratch,
    )


if __name__ == "__main__":
    main()
