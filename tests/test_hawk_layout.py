"""Check both observation layouts on small first-pass parts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "layout_hawk_observations.py"
SPEC = importlib.util.spec_from_file_location("layout_hawk_observations", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
layout_hawk_observations = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(layout_hawk_observations)


@pytest.mark.parametrize("monthly", [False, True])
def test_layout_counts_order_and_month(tmp_path: Path, monthly: bool) -> None:
    source = tmp_path / "stream"
    source.mkdir()
    duckdb.sql(
        "COPY (SELECT * FROM (VALUES "
        "('2b', TIMESTAMP '2024-02-02', 3.0::FLOAT), "
        "('2a', TIMESTAMP '2024-01-03', 2.0::FLOAT), "
        "('2a', TIMESTAMP '2024-01-01', 1.0::FLOAT)) "
        "AS t(_fuid, _time, wse)) "
        f"TO {layout_hawk_observations.sql_string(source / 'part-00000.parquet')} "
        "(FORMAT parquet)"
    )
    output = tmp_path / "final"
    layout_hawk_observations.layout(
        source,
        output,
        target_mb=1,
        row_group_rows=2048,
        month_partition=monthly,
        scratch=tmp_path / "scratch" if monthly else None,
    )
    rows = duckdb.sql(
        f"SELECT _fuid, _time, wse FROM read_parquet("
        f"{layout_hawk_observations.sql_string(output / '**/*.parquet')}) "
        "ORDER BY _fuid, _time"
    ).fetchall()
    assert [row[2] for row in rows] == [1.0, 2.0, 3.0]
    for file in output.rglob("*.parquet"):
        keys = duckdb.sql(
            f"SELECT _fuid, _time FROM read_parquet("
            f"{layout_hawk_observations.sql_string(file)})"
        ).fetchall()
        assert keys == sorted(keys)
    if monthly:
        assert (output / "month=2024-01").is_dir()
        assert (output / "month=2024-02").is_dir()
    else:
        assert (output / "data").is_dir()


def test_existing_output_fails(tmp_path: Path) -> None:
    source = tmp_path / "stream"
    source.mkdir()
    (source / "part-00000.parquet").touch()
    with pytest.raises(FileExistsError):
        layout_hawk_observations.layout(source, tmp_path)
