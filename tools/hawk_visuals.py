"""Small dependency-free SVG charts for the HAWK demonstration notebooks."""

from __future__ import annotations

import json
from html import escape


def _rings(geometry):
    kind = geometry["type"]
    coords = geometry["coordinates"]
    if kind == "LineString":
        return [coords]
    if kind == "MultiLineString":
        return coords
    if kind == "Polygon":
        return coords
    if kind == "MultiPolygon":
        return [ring for polygon in coords for ring in polygon]
    raise ValueError(f"Unsupported geometry: {kind}")


def geometry_svg(geojson_rows, title, width=850, height=480):
    """Draw real GeoJSON geometry in lon/lat, with an equal-scale viewport."""
    features = [
        json.loads(row) if isinstance(row, str) else row for row in geojson_rows
    ]
    lines = [ring for feature in features for ring in _rings(feature)]
    points = [point for ring in lines for point in ring]
    if not points:
        raise ValueError("No geometry to draw")
    left, right = min(p[0] for p in points), max(p[0] for p in points)
    bottom, top = min(p[1] for p in points), max(p[1] for p in points)
    sx = (width - 80) / max(right - left, 1e-9)
    sy = (height - 100) / max(top - bottom, 1e-9)
    scale = min(sx, sy)
    cx, cy = (left + right) / 2, (bottom + top) / 2
    paths = []
    for ring in lines:
        coords = []
        for point in ring:
            x = width / 2 + (point[0] - cx) * scale
            y = height / 2 - (point[1] - cy) * scale
            coords.append(f"{x:.1f},{y:.1f}")
        paths.append(
            f'<polyline points="{" ".join(coords)}" fill="none" '
            'stroke="#127e91" stroke-width="1.5"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="#f4f8f8"/>'
        f'<text x="24" y="35" font-size="22" fill="#16324f">'
        f"{escape(title)}</text>"
        + "".join(paths)
        + f'<text x="24" y="{height - 15}" font-size="13" fill="#456">'
        f"{len(features)} features; lon {left:.2f} to {right:.2f}, "
        f"lat {bottom:.2f} to {top:.2f}"
        "</text></svg>"
    )


def series_svg(rows, title, y_label, width=850, height=360):
    """Draw ordered (date-or-label, numeric value) pairs."""
    values = [(str(x), float(y)) for x, y in rows if y is not None]
    if not values:
        raise ValueError("No values to draw")
    lo, hi = min(y for _, y in values), max(y for _, y in values)
    span = max(hi - lo, 1e-9)
    xy = [
        (
            65 + i * (width - 100) / max(len(values) - 1, 1),
            55 + (hi - y) * (height - 125) / span,
        )
        for i, (_, y) in enumerate(values)
    ]
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    ticks = [(0, values[0][0]), (len(values) - 1, values[-1][0])]
    labels = "".join(
        f'<text x="{xy[i][0]:.1f}" y="{height - 27}" font-size="12" '
        f'text-anchor="{"start" if i == 0 else "end"}" fill="#456">'
        f"{escape(label[:16])}</text>"
        for i, label in ticks
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="24" y="30" font-size="21" fill="#16324f">{escape(title)}</text>'
        f'<text x="65" y="52" font-size="12" fill="#456">'
        f"{escape(y_label)}: {lo:.2f} to {hi:.2f}</text>"
        f'<polyline points="{coords}" fill="none" stroke="#e36a36" stroke-width="2.5"/>'
        f"{labels}</svg>"
    )
