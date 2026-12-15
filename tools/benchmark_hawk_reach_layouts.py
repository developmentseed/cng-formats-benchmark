"""Compare reach GeoParquet layouts with fresh-process lookup queries.

The parent process chooses reach IDs and a bounding box from the local full
conversion. Each timed query runs in a new DuckDB process. This avoids
reusing DuckDB's connection cache between measurements, but does not clear
the operating-system or S3 caches. Results are appended to an ignored JSONL
file after each query so a long remote run leaves a useful record.

Run with a Python environment that has DuckDB and its spatial and httpfs
extensions (the shared ../.venv environment on Zac's Mac has these).
The private S3 credentials are read from the AWS CLI profile inside each
worker and are never put in the command line or the result file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

BASE_URI = "s3://cnes-hawk-swot/benchmarks/2026-12-08/reach-pxd0-3f73ca0"
ROOT = Path(__file__).resolve().parents[1]
LOCAL_STATIC = ROOT / "data/reach-full/static-final"
LOCAL_VARIANT = ROOT / "data/reach-full/static-final-rg2000"
LOCAL_OBSERVATIONS = ROOT / "data/reach-full/observations-final/data"


def parquet_glob(directory: str | Path) -> str:
    """Return the DuckDB glob for a directory of Parquet files."""
    return f"{str(directory).rstrip('/')}/*.parquet"


def credentials(profile: str) -> tuple[str, str, str]:
    """Get the configured AWS profile without printing secret values."""

    def get(name: str, required: bool = True) -> str:
        result = subprocess.run(
            ["aws", "configure", "get", name, "--profile", profile],
            capture_output=True,
            text=True,
            check=False,
        )
        value = result.stdout.strip() if result.returncode == 0 else ""
        if required and not value:
            raise RuntimeError(f"AWS profile {profile!r} has no {name}")
        return value

    return (
        get("aws_access_key_id"),
        get("aws_secret_access_key"),
        get("aws_session_token", required=False),
    )


def worker(case: dict) -> dict:
    """Run one timed query in a new DuckDB process."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=4")
    if case["static"].startswith("s3://"):
        con.execute("LOAD httpfs")
        key_id, secret_key, token = credentials(case["profile"])
        statement = (
            "CREATE TEMP SECRET hawk_remote_s3 "
            "(TYPE S3, KEY_ID ?, SECRET ?, REGION 'fr-par', "
            "ENDPOINT 's3.fr-par.scw.cloud', URL_STYLE 'path'"
        )
        values = [key_id, secret_key]
        if token:
            statement += ", SESSION_TOKEN ?"
            values.append(token)
        con.execute(statement + ")", values)
        del key_id, secret_key, token, values

    query = case["query"]
    if query == "attributes":
        sql = "SELECT _fuid, p_wse, p_width FROM read_parquet(?) WHERE _fuid = ?"
        params = [case["static"], case["fuid"]]
    elif query == "geometry":
        sql = "SELECT _fuid, geometry FROM read_parquet(?) WHERE _fuid = ?"
        params = [case["static"], case["fuid"]]
    else:
        con.execute("LOAD spatial")
        envelope = "ST_MakeEnvelope(?, ?, ?, ?)"
        if query == "bbox":
            sql = (
                "SELECT _fuid FROM read_parquet(?) "
                f"WHERE ST_Intersects(geometry, {envelope}) ORDER BY _fuid"
            )
            params = [case["static"], *case["bbox"]]
        elif query == "bbox_join":
            sql = (
                "WITH selected AS (SELECT _fuid FROM read_parquet(?) "
                f"WHERE ST_Intersects(geometry, {envelope})) "
                "SELECT obs._fuid, obs._time, obs.wse "
                "FROM read_parquet(?) AS obs JOIN selected USING (_fuid) "
                "WHERE obs._time >= ? AND obs._time < ? "
                "ORDER BY obs._fuid, obs._time"
            )
            params = [
                case["static"],
                *case["bbox"],
                case["observations"],
                case["start"],
                case["end"],
            ]
        else:
            raise ValueError(f"Unknown query: {query}")

    start = time.perf_counter()
    rows = con.execute(sql, params).fetchall()
    seconds = time.perf_counter() - start
    con.close()
    return {
        "layout": case["layout"],
        "query": query,
        "fuid": case.get("fuid"),
        "trial": case["trial"],
        "seconds": seconds,
        "rows": len(rows),
        "result_sha256": hashlib.sha256(repr(rows).encode()).hexdigest(),
    }


def sample_parameters() -> tuple[list[str], tuple[float, ...], str, str]:
    """Choose three IDs in different files and a box from local data."""
    import duckdb

    files = sorted(LOCAL_STATIC.glob("*.parquet"))
    if len(files) < 3 or not LOCAL_VARIANT.is_dir() or not LOCAL_OBSERVATIONS.is_dir():
        raise FileNotFoundError(
            "Both full static layouts and observations are required"
        )
    con = duckdb.connect()
    con.execute("LOAD spatial")
    chosen = [files[i] for i in (0, len(files) // 2, len(files) - 1)]
    fuids = [
        con.execute(
            "SELECT _fuid FROM read_parquet(?) LIMIT 1", [str(path)]
        ).fetchone()[0]
        for path in chosen
    ]
    observed = con.execute(
        "SELECT _fuid FROM read_parquet(?) LIMIT 1",
        [parquet_glob(LOCAL_OBSERVATIONS)],
    ).fetchone()[0]
    fuids = list(dict.fromkeys([observed, *fuids]))
    bounds = con.execute(
        "SELECT ST_XMin(geometry), ST_YMin(geometry), "
        "ST_XMax(geometry), ST_YMax(geometry) "
        "FROM read_parquet(?) WHERE _fuid = ?",
        [parquet_glob(LOCAL_STATIC), observed],
    ).fetchone()
    if bounds is None:
        raise ValueError("Observed reach is missing from the static dataset")
    bbox = (
        bounds[0] - 0.2,
        bounds[1] - 0.2,
        bounds[2] + 0.2,
        bounds[3] + 0.2,
    )
    first = con.execute(
        "SELECT min(_time) FROM read_parquet(?) WHERE _fuid = ?",
        [parquet_glob(LOCAL_OBSERVATIONS), observed],
    ).fetchone()[0]
    con.close()
    return fuids, bbox, str(first), str(first + timedelta(days=365))


def cases(local: bool, profile: str, trials: int) -> list[dict]:
    """Build the balanced layout and query matrix."""
    fuids, bbox, start, end = sample_parameters()
    paths = {
        "rg20000": (
            parquet_glob(LOCAL_STATIC) if local else parquet_glob(BASE_URI + "/static"),
            parquet_glob(LOCAL_OBSERVATIONS)
            if local
            else parquet_glob(BASE_URI + "/observations"),
        ),
        "rg2000": (
            parquet_glob(LOCAL_VARIANT)
            if local
            else parquet_glob(BASE_URI + "/static-rg2000"),
            parquet_glob(LOCAL_OBSERVATIONS)
            if local
            else parquet_glob(BASE_URI + "/observations"),
        ),
    }
    planned = []
    for trial in range(1, trials + 1):
        for layout, (static, observations) in paths.items():
            for fuid in fuids:
                for query in ("attributes", "geometry"):
                    planned.append(
                        dict(
                            layout=layout,
                            query=query,
                            fuid=fuid,
                            static=static,
                            observations=observations,
                            profile=profile,
                            trial=trial,
                        )
                    )
            for query in ("bbox", "bbox_join"):
                planned.append(
                    dict(
                        layout=layout,
                        query=query,
                        bbox=bbox,
                        start=start,
                        end=end,
                        static=static,
                        observations=observations,
                        profile=profile,
                        trial=trial,
                    )
                )
    random.Random(20261208).shuffle(planned)
    return planned


def summarize(rows: list[dict]) -> None:
    """Print medians and verify that both layouts return the same results."""
    grouped = defaultdict(list)
    fingerprints = defaultdict(set)
    for row in rows:
        key = (row["query"], row["fuid"])
        grouped[(*key, row["layout"])].append(row["seconds"])
        fingerprints[key].add((row["rows"], row["result_sha256"]))
    for key, values in sorted(fingerprints.items()):
        if len(values) != 1:
            raise AssertionError(f"Layout results differ for {key}")
    print("\nquery         layout    trials  median seconds")
    for (query, fuid, layout), seconds in sorted(grouped.items()):
        suffix = f" {fuid}" if fuid else ""
        print(
            f"{query + suffix:28} {layout:8} {len(seconds):6} "
            f"{statistics.median(seconds):14.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", action="store_true", help="read local files")
    parser.add_argument("--profile", default="cnes-scw")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--output", type=Path, help="new ignored JSONL results file")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin))))
        return
    if args.trials < 1:
        parser.error("--trials must be positive")
    output = args.output or ROOT / "data/reach-full" / (
        "local-layout-diagnostic.jsonl"
        if args.local
        else "remote-layout-diagnostic.jsonl"
    )
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    planned = cases(args.local, args.profile, args.trials)
    print(
        f"Running {len(planned)} fresh-process queries; recording to {output}",
        flush=True,
    )
    rows = []
    for i, case in enumerate(planned, 1):
        print(
            f"{i}/{len(planned)} {case['layout']} {case['query']} "
            f"trial {case['trial']}",
            flush=True,
        )
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            input=json.dumps(case),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            print(result.stderr[-3000:], file=sys.stderr)
            raise RuntimeError(
                f"Query {i}/{len(planned)} failed; earlier results are in {output}"
            )
        row = json.loads(result.stdout)
        rows.append(row)
        with output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"  {row['seconds']:.3f} s, {row['rows']} rows", flush=True)
    summarize(rows)


if __name__ == "__main__":
    main()
