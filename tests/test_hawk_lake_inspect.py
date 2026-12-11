"""Check the independent lake export header assessment."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "inspect_hawk_lake_export.py"
SPEC = importlib.util.spec_from_file_location("inspect_hawk_lake_export", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
inspect_hawk_lake_export = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inspect_hawk_lake_export)


def test_header_and_europe_rows(tmp_path: Path, capsys) -> None:
    path = tmp_path / "lake.csv"
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(
            target, fieldnames=sorted(inspect_hawk_lake_export.EXPECTED)
        )
        writer.writeheader()
        writer.writerow({"_fuid": "20001", "_time": "2024-01-01"})
        writer.writerow({"_fuid": "80001", "_time": "2024-01-02"})
    assert inspect_hawk_lake_export.inspect(path, 2)
    output = capsys.readouterr().out
    assert "Rows with European prefix 2: 1" in output
    assert "Missing: []" in output


def test_missing_column_fails(tmp_path: Path) -> None:
    path = tmp_path / "lake.csv"
    path.write_text("_fuid,_time\n20001,2024-01-01\n")
    assert not inspect_hawk_lake_export.inspect(path, 1)
