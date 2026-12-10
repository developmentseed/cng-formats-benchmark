"""Create a local QGIS project for converted HAWK static GeoParquet.

Run with a Python environment that imports PyQGIS. The project is written
under ignored data/ by default; it contains paths to private local files,
not copies of CNES data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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


def vector_layer(path: Path, name: str) -> QgsVectorLayer:
    layer = QgsVectorLayer(str(path), name, "ogr")
    if not layer.isValid():
        raise ValueError(f"QGIS cannot read {path}")
    if layer.crs().authid() != "EPSG:4326":
        raise ValueError(f"Unexpected CRS for {path}: {layer.crs().authid()}")
    return layer


def build(output: Path) -> None:
    lake_files = sorted(LAKES.glob("*.parquet"))
    stream_files = sorted(STREAMS.glob("*.parquet"))
    if len(lake_files) != 1 or len(stream_files) != 5:
        raise ValueError(
            f"Expected one lake and five stream parts, got "
            f"{len(lake_files)} and {len(stream_files)}"
        )

    app = QgsApplication([], False)
    app.initQgis()
    project = QgsProject.instance()
    project.clear()
    project.setTitle("HAWK lakes and streams | local GeoParquet")
    project.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    project.viewSettings().setDefaultViewExtent(
        QgsReferencedRectangle(
            QgsRectangle(-12, 34, 33, 72), project.crs()
        )
    )

    root = project.layerTreeRoot()
    streams_group = root.addGroup("Streams")
    lakes_group = root.addGroup("Lakes")

    for index, path in enumerate(stream_files, start=1):
        layer = vector_layer(path, f"River reaches {index:02d} of 05")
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
    print(
        "Streams: "
        f"{sum(layer.featureCount() for layer in project.mapLayers().values() if layer != lakes):,} "
        f"reach lines in {len(stream_files)} layers"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.output)
