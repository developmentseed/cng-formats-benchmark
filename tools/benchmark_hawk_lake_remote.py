"""Smoke-test the European lake GeoParquet and measurements on private S3.

This is a single-run query check, not a cold-cache or PostGIS comparison.
Credentials stay in the AWS profile and never enter the output file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import duckdb
from benchmark_hawk_reach_layouts import credentials

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "s3://cnes-hawk-swot/benchmarks/2026-12-09/lake-pxd0-europe-2024"


def connect(profile: str) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("LOAD httpfs")
    con.execute("LOAD spatial")
    key_id, secret_key, token = credentials(profile)
    statement = (
        "CREATE TEMP SECRET hawk_lakes_s3 "
        "(TYPE S3, KEY_ID ?, SECRET ?, REGION 'fr-par', "
        "ENDPOINT 's3.fr-par.scw.cloud', URL_STYLE 'path'"
    )
    values = [key_id, secret_key]
    if token:
        statement += ", SESSION_TOKEN ?"
        values.append(token)
    con.execute(statement + ")", values)
    return con


def run(output: Path, profile: str, trial: int) -> None:
    con = connect(profile)
    static = PREFIX + "/static-bbox-rg20000/*.parquet"
    observations = PREFIX + "/observations-quarterly/quarter=*/*/*.parquet"
    local_obs = str(
        ROOT / "data/lake-full/observations-final-quarterly/quarter=*/*/*.parquet"
    )
    lake_id = con.execute(
        "SELECT _fuid FROM read_parquet(?) WHERE wse IS NOT NULL LIMIT 1", [local_obs]
    ).fetchone()[0]
    local_static = str(
        ROOT / "data/lake-static-full-1/static-final-bbox-rg20000/*.parquet"
    )
    bounds = con.execute(
        "SELECT ST_XMin(geometry), ST_YMin(geometry), "
        "ST_XMax(geometry), ST_YMax(geometry) "
        "FROM read_parquet(?) WHERE _fuid = ?",
        [local_static, lake_id],
    ).fetchone()
    xmin, ymin, xmax, ymax = (
        bounds[0] - 0.2,
        bounds[1] - 0.2,
        bounds[2] + 0.2,
        bounds[3] + 0.2,
    )
    spatial = (
        "geometry_bbox.xmin <= ? AND geometry_bbox.xmax >= ? AND "
        "geometry_bbox.ymin <= ? AND geometry_bbox.ymax >= ? AND "
        "ST_Intersects(geometry, ST_MakeEnvelope(?, ?, ?, ?))"
    )
    box = [xmax, xmin, ymax, ymin, xmin, ymin, xmax, ymax]
    cases = [
        (
            "static_id",
            "SELECT _fuid, p_ref_area FROM read_parquet(?) WHERE _fuid = ?",
            [static, lake_id],
        ),
        (
            "observations_id",
            "SELECT _time, wse, area_geom FROM read_parquet(?) "
            "WHERE _fuid = ? ORDER BY _time",
            [observations, lake_id],
        ),
        (
            "static_bbox",
            f"SELECT _fuid FROM read_parquet(?) WHERE {spatial} ORDER BY _fuid",
            [static, *box],
        ),
        (
            "bbox_join_2024",
            f"WITH selected AS (SELECT _fuid FROM read_parquet(?) WHERE {spatial}) "
            "SELECT obs._fuid, obs._time, obs.wse FROM read_parquet(?) AS obs "
            "JOIN selected USING (_fuid) WHERE obs._time >= '2024-01-01' "
            "AND obs._time < '2025-01-01' ORDER BY obs._fuid, obs._time",
            [static, *box, observations],
        ),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        previous = [
            json.loads(line) for line in output.read_text().splitlines() if line
        ]
        if any(row.get("trial", 1) == trial for row in previous):
            raise ValueError(f"Trial {trial} already exists in {output}")
    with output.open("a") as stream:
        for name, sql, params in cases:
            start = time.perf_counter()
            rows = con.execute(sql, params).fetchall()
            seconds = round(time.perf_counter() - start, 3)
            local_params = [
                local_static if p == static else local_obs if p == observations else p
                for p in params
            ]
            local_rows = con.execute(sql, local_params).fetchall()
            digest = hashlib.sha256(repr(rows).encode()).hexdigest()
            if digest != hashlib.sha256(repr(local_rows).encode()).hexdigest():
                raise ValueError(f"Remote/local result mismatch for {name}")
            result = {
                "trial": trial,
                "query": name,
                "seconds": seconds,
                "rows": len(rows),
                "result_sha256": digest,
                "matches_local": True,
            }
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(result, flush=True)
    con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cnes-scw")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/lake-full/remote-query-smoke.jsonl"
    )
    parser.add_argument("--trial", type=int, default=1)
    args = parser.parse_args()
    run(args.output, args.profile, args.trial)
