"""Pure-Python geospatial math: WGS84<->UTM32N, Haversine, bearing, GeoJSON PiP, coord validation."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

from case_lombardia_mcp.config import LOMBARDIA_BORDER_BOUNDS, LOMBARDIA_BOUNDS

# WGS84 Ellipsoid & UTM Zone 32N (EPSG:32632) constants
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_WGS84_E4 = _WGS84_E2 * _WGS84_E2
_WGS84_E6 = _WGS84_E4 * _WGS84_E2
_WGS84_EP2 = _WGS84_E2 / (1.0 - _WGS84_E2)
_UTM_K0 = 0.9996
_UTM32_LON0_RAD = math.radians(9.0)
_UTM_FALSE_EASTING = 500000.0
_EARTH_MEAN_RADIUS_M = 6371008.8


class CoordinateValidationError(ValueError):
    """Raised when input coordinates are invalid, swapped (lon, lat), or outside Lombardia."""


def validate_lombardia_coords(
    lat: float,
    lon: float,
    allow_border_override: bool = False,
) -> tuple[float, float]:
    """Validate (lat, lon) for Lombardia, explicitly detecting swapped (lon, lat) inputs."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise CoordinateValidationError(f"Coordinates must be finite numbers, got ({lat}, {lon})")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise CoordinateValidationError(
            f"Coordinates out of valid WGS84 range: lat={lat}, lon={lon}"
        )

    min_lat, min_lon, max_lat, max_lon = LOMBARDIA_BOUNDS
    b_min_lat, b_min_lon, b_max_lat, b_max_lon = LOMBARDIA_BORDER_BOUNDS

    # Explicitly detect swapped (lon, lat) BEFORE bounds checking (even with border override!)
    if b_min_lon <= lat <= b_max_lon and b_min_lat <= lon <= b_max_lat:
        raise CoordinateValidationError(
            f"Coordinates appear swapped (lon, lat) instead of (lat, lon): "
            f"received lat={lat}, lon={lon}. For Lombardia expected lat in "
            f"[{min_lat}, {max_lat}] and lon in [{min_lon}, {max_lon}]; "
            f"did you mean ({lon}, {lat})?"
        )

    if allow_border_override:
        if not (b_min_lat <= lat <= b_max_lat and b_min_lon <= lon <= b_max_lon):
            raise CoordinateValidationError(
                f"Coordinates ({lat}, {lon}) outside extended Northern Italy border bounds "
                f"lat=[{b_min_lat}, {b_max_lat}], lon=[{b_min_lon}, {b_max_lon}]"
            )
    else:
        if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
            raise CoordinateValidationError(
                f"Coordinates ({lat}, {lon}) outside Lombardia bounds "
                f"lat=[{min_lat}, {max_lat}], lon=[{min_lon}, {max_lon}]. "
                f"Pass allow_border_override=True for border municipalities."
            )

    return float(lat), float(lon)


def wgs84_to_utm32n(lat: float, lon: float) -> tuple[float, float]:
    """Convert WGS84 (lat, lon) in degrees to UTM Zone 32N (easting, northing) in meters.

    Accurate to <1 mm across all of Lombardia (central meridian 9°E).
    """
    phi = math.radians(lat)
    lam = math.radians(lon)

    sin_phi = math.sin(phi)
    cos_phi = math.cos(phi)
    tan_phi = math.tan(phi)

    n = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_phi * sin_phi)
    t = tan_phi * tan_phi
    c = _WGS84_EP2 * cos_phi * cos_phi
    a = cos_phi * (lam - _UTM32_LON0_RAD)

    m = _WGS84_A * (
        (1.0 - _WGS84_E2 / 4.0 - 3.0 * _WGS84_E4 / 64.0 - 5.0 * _WGS84_E6 / 256.0) * phi
        - (3.0 * _WGS84_E2 / 8.0 + 3.0 * _WGS84_E4 / 32.0 + 45.0 * _WGS84_E6 / 1024.0)
        * math.sin(2.0 * phi)
        + (15.0 * _WGS84_E4 / 256.0 + 45.0 * _WGS84_E6 / 1024.0) * math.sin(4.0 * phi)
        - (35.0 * _WGS84_E6 / 3072.0) * math.sin(6.0 * phi)
    )

    a2 = a * a
    a3 = a2 * a
    a4 = a2 * a2
    a5 = a4 * a
    a6 = a4 * a2

    easting = _UTM_FALSE_EASTING + _UTM_K0 * n * (
        a
        + (1.0 - t + c) * a3 / 6.0
        + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * _WGS84_EP2) * a5 / 120.0
    )
    northing = _UTM_K0 * (
        m
        + n
        * tan_phi
        * (
            a2 / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * a4 / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * _WGS84_EP2) * a6 / 720.0
        )
    )
    return easting, northing


def utm32n_to_wgs84(easting: float, northing: float) -> tuple[float, float]:
    """Convert UTM Zone 32N (easting, northing) in meters to WGS84 (lat, lon) in degrees.

    Accurate to <1 mm across all of Lombardia.
    """
    x = easting - _UTM_FALSE_EASTING
    y = northing

    e1 = (1.0 - math.sqrt(1.0 - _WGS84_E2)) / (1.0 + math.sqrt(1.0 - _WGS84_E2))
    e1_2 = e1 * e1
    e1_3 = e1_2 * e1
    e1_4 = e1_2 * e1_2

    m = y / _UTM_K0
    mu = m / (_WGS84_A * (1.0 - _WGS84_E2 / 4.0 - 3.0 * _WGS84_E4 / 64.0 - 5.0 * _WGS84_E6 / 256.0))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1_3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1_2 / 16.0 - 55.0 * e1_4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1_3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1_4 / 512.0) * math.sin(8.0 * mu)
    )

    sin_phi1 = math.sin(phi1)
    cos_phi1 = math.cos(phi1)
    tan_phi1 = math.tan(phi1)

    denom = 1.0 - _WGS84_E2 * sin_phi1 * sin_phi1
    n1 = _WGS84_A / math.sqrt(denom)
    r1 = _WGS84_A * (1.0 - _WGS84_E2) / (denom * math.sqrt(denom))
    t1 = tan_phi1 * tan_phi1
    c1 = _WGS84_EP2 * cos_phi1 * cos_phi1
    d = x / (n1 * _UTM_K0)

    d2 = d * d
    d3 = d2 * d
    d4 = d2 * d2
    d5 = d4 * d
    d6 = d4 * d2

    phi = phi1 - (n1 * tan_phi1 / r1) * (
        d2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * _WGS84_EP2) * d4 / 24.0
        + (
            61.0
            + 90.0 * t1
            + 298.0 * c1
            + 45.0 * t1 * t1
            - 252.0 * _WGS84_EP2
            - 3.0 * c1 * c1
        )
        * d6
        / 720.0
    )

    lam = _UTM32_LON0_RAD + (
        d
        - (1.0 + 2.0 * t1 + c1) * d3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 * c1 + 8.0 * _WGS84_EP2 + 24.0 * t1 * t1)
        * d5
        / 120.0
    ) / cos_phi1

    return math.degrees(phi), math.degrees(lam)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return _EARTH_MEAN_RADIUS_M * c


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute initial forward azimuth in degrees [0, 360) from point 1 to point 2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    eps: float = 1e-12,
) -> bool:
    cross = (py - ay) * (bx - ax) - (px - ax) * (by - ay)
    if abs(cross) > eps:
        return False
    return (
        min(ax, bx) - eps <= px <= max(ax, bx) + eps
        and min(ay, by) - eps <= py <= max(ay, by) + eps
    )


def point_in_ring(lat: float, lon: float, ring: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-ring test where ring vertices are GeoJSON [lon, lat] pairs."""
    n = len(ring)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        if _point_on_segment(lon, lat, xi, yi, xj, yj):
            return True
        if (yi > lat) != (yj > lat):
            x_intersect = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_intersect:
                inside = not inside
        j = i
    return inside


def point_to_segment_distance_m(
    lat: float,
    lon: float,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Shortest distance in meters from `(lat, lon)` to segment `[(lat1, lon1), (lat2, lon2)]`.

    Uses a local equirectangular tangent-plane projection centered at `(lat, lon)`
    (accurate to <0.5% within 5 km).
    """
    cos_lat = math.cos(math.radians(lat))
    m_per_deg_lat = _EARTH_MEAN_RADIUS_M * math.pi / 180.0
    m_per_deg_lon = m_per_deg_lat * cos_lat

    ax = (lon1 - lon) * m_per_deg_lon
    ay = (lat1 - lat) * m_per_deg_lat
    bx = (lon2 - lon) * m_per_deg_lon
    by = (lat2 - lat) * m_per_deg_lat

    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 0.0:
        return math.hypot(ax, ay)

    t = max(0.0, min(1.0, -(ax * dx + ay * dy) / seg_len_sq))
    px = ax + t * dx
    py = ay + t * dy
    return math.hypot(px, py)


def _extract_lat_lon(pt: Sequence[float] | Mapping[str, Any]) -> tuple[float, float]:
    if isinstance(pt, Mapping):
        return float(pt["lat"]), float(pt["lon"])
    return float(pt[0]), float(pt[1])


def point_to_polyline_distance_m(
    lat: float,
    lon: float,
    coords: Sequence[Sequence[float] | Mapping[str, Any]],
) -> float:
    """Shortest distance in meters from `(lat, lon)` to a polyline of `(lat, lon)` vertices.

    Each vertex may be a `(lat, lon)` sequence or a `{"lat": ..., "lon": ...}` mapping
    (as returned by Overpass `out tags geom;`). Raises `ValueError` if `coords` is empty.
    """
    pts = [_extract_lat_lon(pt) for pt in coords]
    if not pts:
        raise ValueError("Polyline coords cannot be empty")
    if len(pts) == 1:
        return haversine_m(lat, lon, pts[0][0], pts[0][1])
    return min(
        point_to_segment_distance_m(lat, lon, a[0], a[1], b[0], b[1])
        for a, b in itertools.pairwise(pts)
    )


def _point_in_polygon_coords(
    lat: float,
    lon: float,
    polygon_rings: Sequence[Sequence[Sequence[float]]],
) -> bool:
    if not polygon_rings:
        return False
    if not point_in_ring(lat, lon, polygon_rings[0]):
        return False
    return not any(point_in_ring(lat, lon, hole) for hole in polygon_rings[1:])


def point_in_geojson(lat: float, lon: float, geometry: Mapping[str, Any] | None) -> bool:
    """Test whether (lat, lon) falls inside a GeoJSON Polygon or MultiPolygon (handling holes)."""
    if not isinstance(geometry, Mapping):
        return False
    geom = geometry.get("geometry") if geometry.get("type") == "Feature" else geometry
    if not isinstance(geom, Mapping):
        return False
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        return False
    if gtype == "Polygon":
        return _point_in_polygon_coords(lat, lon, coords)
    if gtype == "MultiPolygon":
        return any(_point_in_polygon_coords(lat, lon, poly) for poly in coords)
    raise ValueError(f"Unsupported GeoJSON geometry type for point_in_geojson: {gtype!r}")


def geojson_bbox(geometry: Mapping[str, Any] | None) -> tuple[float, float, float, float]:
    """Compute (min_lat, min_lon, max_lat, max_lon) bounding box for a Polygon/MultiPolygon."""
    if not isinstance(geometry, Mapping):
        raise ValueError("GeoJSON geometry must be a dict")
    geom = geometry.get("geometry") if geometry.get("type") == "Feature" else geometry
    if not isinstance(geom, Mapping):
        raise ValueError("GeoJSON Feature has null or invalid geometry")
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        raise ValueError("GeoJSON geometry has empty coordinates")

    min_lat = math.inf
    min_lon = math.inf
    max_lat = -math.inf
    max_lon = -math.inf

    if gtype == "Polygon":
        polygons = [coords]
    elif gtype == "MultiPolygon":
        polygons = coords
    else:
        raise ValueError(f"Unsupported GeoJSON geometry type for geojson_bbox: {gtype!r}")

    for poly in polygons:
        for ring in poly:
            for pt in ring:
                lon_v, lat_v = float(pt[0]), float(pt[1])
                if lat_v < min_lat:
                    min_lat = lat_v
                if lat_v > max_lat:
                    max_lat = lat_v
                if lon_v < min_lon:
                    min_lon = lon_v
                if lon_v > max_lon:
                    max_lon = lon_v

    if not math.isfinite(min_lat):
        raise ValueError("GeoJSON geometry contains no coordinate vertices")
    return min_lat, min_lon, max_lat, max_lon
