#!/usr/bin/env python3
"""Check the new 2024 lake observation CSV header and a bounded row sample.

Run on the CNES HPC where Mathilde placed the file. This reads the CSV and
prints counts only; it does not write any CNES data. Use --all-rows for a full
scan once the bounded check succeeds.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

EXPECTED = {
    "_fuid",
    "_time",
    "cycle_number",
    "pass_number",
    "wse",
    "wse_u",
    "area_geom",
    "qual_f_b",
    "crid",
    "wse_r_u",
    "wse_std",
    "geoid_hght",
    "area_total",
    "area_tot_u",
    "ds1_l",
    "ds1_l_u",
    "ds1_q",
    "ds1_q_u",
    "ds2_l",
    "ds2_l_u",
    "ds2_q",
    "ds2_q_u",
    "xtrk_dist",
    "dark_frac",
    "n_overlap",
    "n_shared",
    "partial_f",
    "ice_clim_f",
    "ice_dyn_f",
    "quality_f",
    "xovr_cal_q",
    "xovr_cal_c",
    "layovr_val",
    "product_counter",
}


def inspect(path: Path, max_rows: int | None) -> bool:
    """Report the exact header and identifier counts; return schema validity."""
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8-sig", buffering=1 << 20) as source:
        reader = csv.DictReader(source)
        names = reader.fieldnames or []
        missing = sorted(EXPECTED - set(names))
        extra = sorted(set(names) - EXPECTED)
        print(f"Header ({len(names)} columns): {', '.join(names)}")
        print(f"Missing: {missing}")
        print(f"Extra: {extra}")
        if len(names) != len(set(names)):
            print("Duplicate column names in header", file=sys.stderr)
            return False
        if missing or extra:
            return False

        prefixes: Counter[str] = Counter()
        invalid_time = 0
        invalid_rows = 0
        rows = 0
        for row in reader:
            if max_rows is not None and rows >= max_rows:
                break
            if None in row or any(value is None for value in row.values()):
                invalid_rows += 1
            fuid = row["_fuid"] or ""
            prefixes[fuid[:1] or "<empty>"] += 1
            if not fuid:
                invalid_rows += 1
            if not (row["_time"] or "").startswith("2024"):
                invalid_time += 1
            rows += 1
        print(f"Rows scanned: {rows:,}")
        print(f"Rows with European prefix 2: {prefixes['2']:,}")
        print(f"Other prefixes: {dict(sorted(prefixes.items()))}")
        print(f"Rows outside 2024 or missing _time: {invalid_time:,}")
        print(f"Malformed rows or missing _fuid: {invalid_rows:,}")
        if max_rows is not None:
            print("Bounded sample only; these counts are not a full-file estimate")
        return invalid_time == 0 and invalid_rows == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--all-rows", action="store_true")
    args = parser.parse_args()
    if args.max_rows < 1:
        parser.error("--max-rows must be positive")
    if not inspect(args.csv, None if args.all_rows else args.max_rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
