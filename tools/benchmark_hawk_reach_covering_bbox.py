"""Compare S3 reach spatial queries with GeoParquet covering bbox columns.

Run two fresh-process trials per layout and query. Append to the existing
remote-layout-diagnostic.jsonl without changing its earlier measurements.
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
from pathlib import Path

import benchmark_hawk_reach_layouts as base

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ("bbox_indexed", "bbox_join_indexed")


def worker(case: dict) -> dict:
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=4")
    if case["static"].startswith("s3://"):
        con.execute("LOAD httpfs")
        key_id, secret_key, token = base.credentials(case["profile"])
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
    con.execute("LOAD spatial")
    xmin, ymin, xmax, ymax = case["bbox"]
    prefilter = (
        "geometry_bbox.xmin <= ? AND geometry_bbox.xmax >= ? AND "
        "geometry_bbox.ymin <= ? AND geometry_bbox.ymax >= ? AND "
        "ST_Intersects(geometry, ST_MakeEnvelope(?, ?, ?, ?))"
    )
    parameters = [case["static"], xmax, xmin, ymax, ymin, xmin, ymin, xmax, ymax]
    if case["query"] == "bbox_indexed":
        sql = f"SELECT _fuid FROM read_parquet(?) WHERE {prefilter} ORDER BY _fuid"
    elif case["query"] == "bbox_join_indexed":
        sql = (
            f"WITH selected AS (SELECT _fuid FROM read_parquet(?) WHERE {prefilter}) "
            "SELECT obs._fuid, obs._time, obs.wse "
            "FROM read_parquet(?) AS obs JOIN selected USING (_fuid) "
            "WHERE obs._time >= ? AND obs._time < ? "
            "ORDER BY obs._fuid, obs._time"
        )
        parameters.extend([case["observations"], case["start"], case["end"]])
    else:
        raise ValueError(case["query"])
    start = time.perf_counter()
    rows = con.execute(sql, parameters).fetchall()
    seconds = time.perf_counter() - start
    con.close()
    return {
        "layout": case["layout"],
        "query": case["query"],
        "fuid": None,
        "trial": case["trial"],
        "seconds": seconds,
        "rows": len(rows),
        "result_sha256": hashlib.sha256(repr(rows).encode()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--profile", default="cnes-scw")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin))))
        return
    if args.trials < 1:
        parser.error("--trials must be positive")
    output = args.output or ROOT / "data/reach-full/remote-layout-diagnostic.jsonl"
    previous = (
        [json.loads(line) for line in output.read_text().splitlines()]
        if output.exists()
        else []
    )
    if any(row["query"] in QUERIES for row in previous):
        raise FileExistsError(f"Indexed results already present in {output}")
    if not args.local and len(previous) != 40:
        raise ValueError("Expected the 40 original remote results before appending")
    _, bbox, start, end = base.sample_parameters()
    paths = {
        "rg20000": (
            base.parquet_glob(ROOT / "data/reach-full/static-final-bbox")
            if args.local
            else base.parquet_glob(base.BASE_URI + "/static-bbox")
        ),
        "rg2000": (
            base.parquet_glob(ROOT / "data/reach-full/static-final-rg2000-bbox")
            if args.local
            else base.parquet_glob(base.BASE_URI + "/static-rg2000-bbox")
        ),
    }
    observations = (
        base.parquet_glob(base.LOCAL_OBSERVATIONS)
        if args.local
        else base.parquet_glob(base.BASE_URI + "/observations")
    )
    cases = [
        dict(
            layout=layout,
            query=query,
            trial=trial,
            static=static,
            observations=observations,
            bbox=bbox,
            start=start,
            end=end,
            profile=args.profile,
        )
        for trial in range(1, args.trials + 1)
        for layout, static in paths.items()
        for query in QUERIES
    ]
    random.Random(20261209).shuffle(cases)
    rows = []
    print(
        f"Running {len(cases)} indexed spatial queries; appending to {output}",
        flush=True,
    )
    for i, case in enumerate(cases, 1):
        print(
            f"{i}/{len(cases)} {case['layout']} {case['query']} trial {case['trial']}",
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
                f"Query {i}/{len(cases)} failed; prior results remain in {output}"
            )
        row = json.loads(result.stdout)
        baseline = "bbox" if row["query"] == "bbox_indexed" else "bbox_join"
        expected = {
            (old["rows"], old["result_sha256"])
            for old in previous
            if old["query"] == baseline
        }
        if expected and (row["rows"], row["result_sha256"]) not in expected:
            raise AssertionError(f"Indexed result differs from {baseline}")
        rows.append(row)
        with output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"  {row['seconds']:.3f} s, {row['rows']} rows", flush=True)
    base.summarize(rows)
    for query in QUERIES:
        a = statistics.median(
            r["seconds"]
            for r in rows
            if r["query"] == query and r["layout"] == "rg2000"
        )
        b = statistics.median(
            r["seconds"]
            for r in rows
            if r["query"] == query and r["layout"] == "rg20000"
        )
        print(f"{query}: rg2000 gain {(b - a) / b * 100:+.1f}%", flush=True)


if __name__ == "__main__":
    main()
