"""Create a QGIS project for local or private-S3 HAWK static GeoParquet.

Run with a Python environment that imports PyQGIS. The project is written
under ignored data/ by default and contains only file paths, never credentials.
For S3, launch QGIS with the same AWS profile and GDAL endpoint environment.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsFillSymbol,
    QgsLineSymbol,
    QgsProject,
    QgsRectangle,
    QgsReferencedRectangle,
    QgsVectorLayer,
)

ROOT = Path(__file__).resolve().parents[1]
LAKES = ROOT / "data/lake-static-full-1/static-final-bbox-rg20000"
STREAMS = ROOT / "data/reach-full/static-final-rg2000-bbox"
DEFAULT_OUTPUT = ROOT / "data/qgis/hawk-lakes-streams.qgz"
REMOTE_OUTPUT = ROOT / "data/qgis/hawk-lakes-streams-s3.qgz"
REMOTE_LAKES = (
    "s3://cnes-hawk-swot/benchmarks/2026-12-09/"
    "lake-pxd0-europe-2024/static-bbox-rg20000/"
)
REMOTE_STREAMS = (
    "s3://cnes-hawk-swot/benchmarks/2026-12-08/reach-pxd0-3f73ca0/static-rg2000-bbox/"
)
S3_ENDPOINT = "https://s3.fr-par.scw.cloud"
ANNECY_VIEW = QgsRectangle(5.8, 45.7, 6.4, 46.2)


def remote_parquet_files(prefix: str, profile: str) -> list[str]:
    """List one remote layout; the returned QGIS paths read S3 directly."""
    uri = urlparse(prefix)
    if uri.scheme != "s3" or not uri.netloc:
        raise ValueError(f"Expected an s3:// bucket prefix, got {prefix}")
    key_prefix = uri.path.lstrip("/").rstrip("/") + "/"
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            uri.netloc,
            "--prefix",
            key_prefix,
            "--profile",
            profile,
            "--endpoint-url",
            S3_ENDPOINT,
            "--query",
            "Contents[].Key",
            "--output",
            "json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    keys = json.loads(result.stdout) or []
    return sorted(
        f"/vsis3/{uri.netloc}/{key}" for key in keys if key.endswith(".parquet")
    )


def vector_layer(path: str | Path, name: str) -> QgsVectorLayer:
    layer = QgsVectorLayer(str(path), name, "ogr")
    if not layer.isValid():
        raise ValueError(f"QGIS cannot read {path}")
    if layer.crs().authid() != "EPSG:4326":
        raise ValueError(f"Unexpected CRS for {path}: {layer.crs().authid()}")
    return layer


def build(
    output: Path,
    *,
    remote: bool = False,
    profile: str = "cnes-scw",
    lake_prefix: str = REMOTE_LAKES,
    stream_prefix: str = REMOTE_STREAMS,
) -> None:
    if remote:
        lake_files = remote_parquet_files(lake_prefix, profile)
        stream_files = remote_parquet_files(stream_prefix, profile)
    else:
        lake_files = sorted(LAKES.glob("*.parquet"))
        stream_files = sorted(STREAMS.glob("*.parquet"))
    if len(lake_files) != 1 or not stream_files:
        raise ValueError(
            f"Expected one lake and at least one stream part, got "
            f"{len(lake_files)} and {len(stream_files)}"
        )

    app = QgsApplication([], False)
    app.initQgis()
    project = QgsProject.instance()
    project.clear()
    source = "S3" if remote else "local"
    project.setTitle(f"HAWK lakes and streams | {source} GeoParquet")
    project.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
    project.setFilePathStorage(
        Qgis.FilePathType.Absolute if remote else Qgis.FilePathType.Relative
    )
    project.viewSettings().setDefaultViewExtent(
        QgsReferencedRectangle(
            ANNECY_VIEW if remote else QgsRectangle(-12, 34, 33, 72), project.crs()
        )
    )

    root = project.layerTreeRoot()
    streams_group = root.addGroup("Streams")
    lakes_group = root.addGroup("Lakes")

    for index, path in enumerate(stream_files, start=1):
        layer = vector_layer(
            path, f"River reaches {index:02d} of {len(stream_files):02d}"
        )
        layer.renderer().setSymbol(
            QgsLineSymbol.createSimple(
                {"line_color": "207,63,2,255", "line_width": "0.35"}
            )
        )
        project.addMapLayer(layer, False)
        streams_group.addLayer(layer)

    lakes = vector_layer(lake_files[0], "European lakes | static outlines")
    lakes.renderer().setSymbol(
        QgsFillSymbol.createSimple(
            {
                "color": "46,134,171,90",
                "outline_color": "13,78,121,255",
                "outline_width": "0.20",
            }
        )
    )
    project.addMapLayer(lakes, False)
    lakes_group.addLayer(lakes)

    output.parent.mkdir(parents=True, exist_ok=True)
    project.setFileName(str(output))
    if not project.write():
        raise RuntimeError(f"Failed to write QGIS project: {output}")
    print(f"Wrote {output}")
    print(f"Lakes: {lakes.featureCount():,} polygons in {len(lake_files)} layer")
    reach_count = sum(
        layer.featureCount() for layer in project.mapLayers().values() if layer != lakes
    )
    print(f"Streams: {reach_count:,} reach lines in {len(stream_files)} layers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", action="store_true", help="Use S3 via GDAL /vsis3/")
    parser.add_argument("--profile", default="cnes-scw")
    parser.add_argument("--lake-prefix", default=REMOTE_LAKES)
    parser.add_argument("--stream-prefix", default=REMOTE_STREAMS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (REMOTE_OUTPUT if args.remote else DEFAULT_OUTPUT)
    build(
        output,
        remote=args.remote,
        profile=args.profile,
        lake_prefix=args.lake_prefix,
        stream_prefix=args.stream_prefix,
    )
