"""Small checks for the streamed HAWK CSV first pass."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "stream_hawk_csv.py"
SPEC = importlib.util.spec_from_file_location("stream_hawk_csv", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
stream_hawk_csv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stream_hawk_csv)


def test_explicit_schema_and_europe_filter(tmp_path: Path) -> None:
    csv = (
        b"_fuid,_time,wse\n"
        b"20001,2024-01-01 00:00:00,12.5\n"
        b"80001,2024-01-02 00:00:00,\n"
        b"20002,2024-01-03 00:00:00,13.5\n"
    )
    types = {
        "_fuid": pa.string(),
        "_time": pa.timestamp("us"),
        "wse": pa.float32(),
    }
    table = pa.concat_tables(
        list(stream_hawk_csv.read_tables(pa.BufferReader(csv), types))
    )
    europe = stream_hawk_csv.filter_fuid(table, "2")
    assert europe.column("_fuid").to_pylist() == ["20001", "20002"]
    assert europe.schema == pa.schema(list(types.items()))

    writer = stream_hawk_csv.PartWriter(tmp_path)
    writer.add(europe, 1)
    written = pq.read_table(tmp_path / "part-00000.parquet")
    assert written.equals(europe)


def test_schema_mismatch_and_existing_output_fail(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not match schema"):
        list(
            stream_hawk_csv.read_tables(
                pa.BufferReader(b"_fuid,wse\n2,1\n"),
                {"_fuid": pa.string(), "_time": pa.timestamp("us")},
            )
        )
    with pytest.raises(FileExistsError):
        stream_hawk_csv.convert("unused.csv", tmp_path)


def test_inference_keeps_fuid_as_text() -> None:
    tables = list(
        stream_hawk_csv.read_tables(
            pa.BufferReader(b"_fuid,wse\n00123,1.5\n20001,2.5\n")
        )
    )
    assert tables[0].column("_fuid").to_pylist() == ["00123", "20001"]


def test_geometry_decode_keeps_shape_and_srid(tmp_path: Path) -> None:
    shapely = pytest.importorskip("shapely")
    geometry = shapely.set_srid(shapely.Point(1, 2), 4326)
    hex_ewkb = shapely.to_wkb(geometry, include_srid=True, hex=True)
    source = pa.table({"_fuid": ["2"], "wkb_geometry": [hex_ewkb]})
    writer = stream_hawk_csv.PartWriter(tmp_path)
    decoded = writer.decode(source, "wkb_geometry")
    assert writer.srid == 4326
    assert decoded.column_names == ["_fuid", "geometry"]
    assert shapely.from_wkb(decoded["geometry"][0].as_py()).equals(geometry)
