"""Check the static reach second pass with small GeoParquet parts."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "layout_hawk_static.py"
SPEC = importlib.util.spec_from_file_location("layout_hawk_static", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
layout_hawk_static = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(layout_hawk_static)


@pytest.mark.skipif(
    shutil.which("gdal") is None or shutil.which("ogr2ogr") is None,
    reason="GDAL Parquet command-line tools unavailable",
)
def test_hilbert_layout_preserves_features_and_geo_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_data = Path("/opt/homebrew/share/proj")
    if proj_data.is_dir():
        monkeypatch.setenv("PROJ_DATA", str(proj_data))
    source = tmp_path / "stream"
    source.mkdir()
    for index, coords in enumerate(([(0, 0), (2, 2)], [(1, 1), (3, 3)])):
        geojson = source / f"part-{index:05d}.geojson"
        geojson.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"_fuid": str(2 * index + position)},
                            "geometry": {"type": "Point", "coordinates": [x, y]},
                        }
                        for position, (x, y) in enumerate(coords)
                    ],
                }
            )
        )
        subprocess.run(
            [
                "ogr2ogr",
                "-f",
                "Parquet",
                str(source / f"part-{index:05d}.parquet"),
                str(geojson),
                "-lco",
                "COMPRESSION=ZSTD",
                "-lco",
                "GEOMETRY_ENCODING=WKB",
            ],
            check=True,
            env=os.environ.copy(),
            capture_output=True,
        )
    output = tmp_path / "final"
    layout_hawk_static.layout(
        source, output, feature_limit=2, row_group_rows=2, scratch=tmp_path / "scratch"
    )
    files = sorted(output.glob("*.parquet"))
    assert len(files) == 2
    assert sum(pq.ParquetFile(path).metadata.num_rows for path in files) == 4
    assert all(b"geo" in pq.ParquetFile(path).metadata.metadata for path in files)
