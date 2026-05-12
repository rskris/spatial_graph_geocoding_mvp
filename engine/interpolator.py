"""
Road segment interpolation for addresses not found as exact points.

Strategy: for a query "1234 Main St", find all known address points
on "Main St" and linearly interpolate coordinates between the nearest
bracketing house numbers. Falls back to street centroid if no bracket found.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from shapely.geometry import LineString, Point

from .normalizer import ParsedAddress


def _haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Distance in meters between two WGS84 points."""
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


class StreetInterpolator:
    """
    Builds per-street address tables from address index candidates
    and interpolates coordinates for any house number on that street.
    """

    def __init__(self):
        # road_canonical → sorted list of (house_number_int, lon, lat)
        self._street_tables: Dict[str, List[Tuple[int, float, float]]] = {}

    def build_from_address_index(self, address_index) -> "StreetInterpolator":
        """Populate street tables from an AddressIndex."""
        by_street: Dict[str, List[Tuple[int, float, float]]] = defaultdict(list)
        for street, candidates in address_index._by_street.items():
            for c in candidates:
                try:
                    num = int(re.sub(r"\D", "", c["house_number"]))
                except (ValueError, TypeError):
                    continue
                by_street[street].append((num, c["lon"], c["lat"]))

        for street, points in by_street.items():
            self._street_tables[street] = sorted(points, key=lambda x: x[0])

        return self

    def interpolate(self, parsed: ParsedAddress) -> Optional[dict]:
        """
        Return interpolated (lon, lat) for parsed.house_number on parsed.road_canonical.
        Returns None if the street is unknown or the number is not bracketed.
        """
        table = self._street_tables.get(parsed.road_canonical)
        if not table:
            return None

        try:
            target = int(re.sub(r"\D", "", parsed.house_number))
        except (ValueError, TypeError):
            return None

        if not target:
            return None

        # Find bracketing entries
        below = [(n, lon, lat) for n, lon, lat in table if n <= target]
        above = [(n, lon, lat) for n, lon, lat in table if n >= target]

        if not below and not above:
            return None

        # Exact match
        if below and below[-1][0] == target:
            n, lon, lat = below[-1]
            return {"lon": lon, "lat": lat, "interpolation": "exact_point", "matched_number": n}

        # Interpolate between nearest below and above
        if below and above:
            lo_n, lo_lon, lo_lat = below[-1]
            hi_n, hi_lon, hi_lat = above[0]
            if lo_n == hi_n:
                return {"lon": lo_lon, "lat": lo_lat, "interpolation": "exact_point", "matched_number": lo_n}
            t = (target - lo_n) / (hi_n - lo_n)
            lon = lo_lon + t * (hi_lon - lo_lon)
            lat = lo_lat + t * (hi_lat - lo_lat)
            return {
                "lon": lon,
                "lat": lat,
                "interpolation": "linear",
                "bracket_low": lo_n,
                "bracket_high": hi_n,
            }

        # Extrapolate from the closest end (lower confidence)
        anchor = below[-1] if below else above[0]
        return {
            "lon": anchor[1],
            "lat": anchor[2],
            "interpolation": "extrapolated",
            "matched_number": anchor[0],
        }

    def street_centroid(self, road_canonical: str) -> Optional[dict]:
        """Return the centroid of all known points on a street."""
        table = self._street_tables.get(road_canonical)
        if not table:
            return None
        lons = [lon for _, lon, _ in table]
        lats = [lat for _, _, lat in table]
        return {
            "lon": sum(lons) / len(lons),
            "lat": sum(lats) / len(lats),
            "interpolation": "street_centroid",
            "point_count": len(table),
        }


# Lazy import to avoid circular dependency
import re
