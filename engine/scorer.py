"""
Confidence scoring and precision levels for the SBC geocoding engine.

Precision hierarchy (highest → lowest):
  parcel              Graph-confirmed: address linked through building to a parcel polygon
  structure           Graph-confirmed: address linked to a building footprint
  address_point       Exact or fuzzy match on an Overture/Assessor address point
  street_interpolated House number interpolated along a road segment
  street_centroid     Street midpoint (road matched, no number)
  postcode            ZIP-code centroid fallback
  unknown             No match

Each precision level carries a base confidence ceiling. The final
confidence is the ceiling scaled by match quality (fuzzy score, house-
number closeness) and adjusted by graph confirmation and city agreement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class PrecisionLevel(str, Enum):
    PARCEL = "parcel"                         # graph: address → building → parcel
    STRUCTURE = "structure"                   # graph: address → building footprint
    ADDRESS_POINT = "address_point"           # Overture / Assessor address point
    STREET_INTERPOLATED = "street_interpolated"  # road-segment interpolation
    STREET_CENTROID = "street_centroid"       # street midpoint
    POSTCODE = "postcode"                     # ZIP centroid
    UNKNOWN = "unknown"


# Maximum confidence attainable at each precision level
_PRECISION_CEILING: Dict[PrecisionLevel, float] = {
    PrecisionLevel.PARCEL:               1.00,
    PrecisionLevel.STRUCTURE:            0.95,
    PrecisionLevel.ADDRESS_POINT:        0.90,
    PrecisionLevel.STREET_INTERPOLATED:  0.70,
    PrecisionLevel.STREET_CENTROID:      0.35,
    PrecisionLevel.POSTCODE:             0.20,
    PrecisionLevel.UNKNOWN:              0.00,
}


def precision_ceiling(level: PrecisionLevel) -> float:
    return _PRECISION_CEILING.get(level, 0.0)


# Keep backwards-compatible alias used in a few places
def base_confidence(level: PrecisionLevel) -> float:
    return precision_ceiling(level)


def apply_match_quality(base: float, fuzzy_score: float) -> float:
    """
    Scale a base confidence by fuzzy match quality (0–100).
    Exact matches (score=100) are unchanged.
    Penalises quadratically for low-quality matches.
    """
    if fuzzy_score >= 100:
        return base
    quality = fuzzy_score / 100.0
    return round(base * (0.4 + 0.6 * quality), 4)


def score_interpolation(base: float, interp_type: str) -> float:
    adjustments = {
        "exact_point":    0.0,
        "linear":         0.0,
        "extrapolated":  -0.15,
        "street_centroid": -0.10,
    }
    return max(0.0, base + adjustments.get(interp_type, 0.0))


# ------------------------------------------------------------------
# Confidence breakdown
# ------------------------------------------------------------------

@dataclass
class ConfidenceBreakdown:
    """
    Explainable confidence score with contributing factors.

    base_score     : ceiling for the matched precision level
    match_quality  : 0.0–1.0 — how well the query matched the record
    graph_bonus    : 0.0–0.08 — reward for graph-confirmed building/parcel link
    city_match     : -0.05–0.03 — reward/penalty for admin-division agreement
    final          : pre-computed, clamped to [0.0, 1.0]
    """
    base_score: float = 0.0
    match_quality: float = 1.0
    graph_bonus: float = 0.0
    city_match: float = 0.0

    def __post_init__(self):
        raw = self.base_score * self.match_quality + self.graph_bonus + self.city_match
        # Store as a plain attribute so every access is O(1) with no recompute
        object.__setattr__(self, "_final", round(max(0.0, min(1.0, raw)), 4))

    @property
    def final(self) -> float:
        return self._final  # type: ignore[attr-defined]

    def to_dict(self) -> dict:
        return {
            "base_score": self.base_score,
            "match_quality": round(self.match_quality, 4),
            "graph_bonus": round(self.graph_bonus, 4),
            "city_match": round(self.city_match, 4),
            "final": self._final,  # type: ignore[attr-defined]
        }


def compute_city_match(parsed_city: str, divisions: List[dict]) -> float:
    """
    Return a small confidence adjustment based on whether the query's city
    field agrees with the graph's division names.

    +0.03  exact name match
    +0.01  partial / token match
     0.00  no city in query or no divisions
    -0.05  explicit mismatch (city present but no division agrees)
    """
    if not parsed_city or not divisions:
        return 0.0

    city_lower = parsed_city.lower().strip()
    for div in divisions:
        name = (div.get("name") or "").lower()
        if name == city_lower:
            return 0.03
        if city_lower in name or name in city_lower:
            return 0.01

    return -0.05


# ------------------------------------------------------------------
# Result dataclasses
# ------------------------------------------------------------------

@dataclass
class GeocodingResult:
    lon: float
    lat: float
    confidence: float
    precision: PrecisionLevel
    matched_address: str = ""
    source: str = ""
    matched_node_id: Optional[str] = None    # address/building node_id for graph traversal
    apn: str = ""
    land_use: str = ""
    year_built: Optional[float] = None
    sq_footage: Optional[float] = None
    net_av: Optional[float] = None
    components: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
    graph_context: Optional[dict] = None

    def to_dict(self) -> dict:
        def _clean(v):
            if v is None:
                return None
            try:
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    return None
            except (TypeError, ValueError):
                pass
            return v

        return {
            "lon": self.lon,
            "lat": self.lat,
            "confidence": self.confidence,
            "precision": self.precision.value,
            "confidence_breakdown": self.confidence_breakdown.to_dict() if self.confidence_breakdown else None,
            "matched_address": self.matched_address,
            "source": self.source,
            "apn": self.apn,
            "land_use": self.land_use,
            "year_built": _clean(self.year_built),
            "sq_footage": _clean(self.sq_footage),
            "net_av": _clean(self.net_av),
            "graph_context": self.graph_context,
            "components": self.components or {},
            "metadata": self.metadata or {},
        }


@dataclass
class ReverseResult:
    lon: float
    lat: float
    precision: PrecisionLevel = PrecisionLevel.UNKNOWN
    confidence: float = 0.0
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
    nearest_address: Optional[str] = None
    address_distance_m: Optional[float] = None
    matched_node_id: Optional[str] = None
    parcel: Optional[dict] = None
    building: Optional[dict] = None
    road: Optional[str] = None
    road_distance_m: Optional[float] = None
    graph_context: Optional[dict] = None

    def to_dict(self) -> dict:
        def _deep_clean(obj):
            if isinstance(obj, dict):
                return {k: _deep_clean(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_deep_clean(v) for v in obj]
            if obj is None:
                return None
            try:
                if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
                    return None
            except Exception:
                pass
            return obj

        return {
            "query": {"lon": self.lon, "lat": self.lat},
            "precision": self.precision.value,
            "confidence": self.confidence,
            "confidence_breakdown": self.confidence_breakdown.to_dict() if self.confidence_breakdown else None,
            "nearest_address": self.nearest_address,
            "address_distance_m": self.address_distance_m,
            "parcel": _deep_clean(self.parcel),
            "building": _deep_clean(self.building),
            "road": self.road,
            "road_distance_m": self.road_distance_m,
            "graph_context": _deep_clean(self.graph_context),
        }
