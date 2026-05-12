from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


# ── Request models ───────────────────────────────────────────────────────────

class GeocodeRequest(BaseModel):
    address: str


class BatchGeocodeRequest(BaseModel):
    addresses: List[str]


class ReverseRequest(BaseModel):
    lat: float
    lon: float


# ── Shared sub-models ────────────────────────────────────────────────────────

class ConfidenceBreakdown(BaseModel):
    """Explainable breakdown of how the final confidence score was computed."""
    base_score: float
    match_quality: float
    graph_bonus: float
    city_match: float
    final: float


class DivisionInfo(BaseModel):
    """Administrative division (city, county, neighborhood) from the property graph."""
    name: Optional[str] = None
    subtype: Optional[str] = None
    admin_level: Optional[float] = None


class BuildingInfo(BaseModel):
    """Building footprint metadata from the property graph."""
    node_id: Optional[str] = None
    height: Optional[float] = None
    num_floors: Optional[float] = None
    subtype: Optional[str] = None
    name: Optional[str] = None


class ParcelInfo(BaseModel):
    """Parcel (SBC Assessor) metadata from the property graph."""
    node_id: Optional[str] = None
    apn: Optional[str] = None
    situs1: Optional[str] = None
    situs2: Optional[str] = None
    land_use: Optional[str] = None
    acreage: Optional[float] = None
    year_built: Optional[Any] = None
    sq_footage: Optional[float] = None
    net_av: Optional[float] = None
    containment: Optional[bool] = None      # reverse only: point inside polygon?
    distance_m: Optional[float] = None      # reverse only: distance to nearest parcel


class GraphContext(BaseModel):
    """
    Property-graph enrichment attached to every geocoding result.

    building           — linked building footprint (if graph has HAS_ADDRESS edge)
    parcel             — linked parcel (if graph has Building→ON_PARCEL edge)
    divisions          — administrative divisions (city, county, neighborhood)
    precision_upgrade  — "parcel" | "structure" | null  (what the graph contributed)
    """
    building: Optional[BuildingInfo] = None
    parcel: Optional[ParcelInfo] = None
    divisions: List[DivisionInfo] = []
    precision_upgrade: Optional[str] = None


# ── Forward geocoding ────────────────────────────────────────────────────────

class GeocodeResponse(BaseModel):
    """
    Forward geocoding result.

    precision values:
      parcel              — address confirmed through graph to a parcel polygon
      structure           — address confirmed through graph to a building footprint
      address_point       — matched Overture / Assessor address point
      street_interpolated — house number interpolated along road segment
      street_centroid     — street midpoint (no number match)
      postcode            — ZIP-code centroid fallback
      unknown             — no match
    """
    query: str
    found: bool = False

    # Core geocode output
    lon: Optional[float] = None
    lat: Optional[float] = None
    confidence: Optional[float] = None
    precision: Optional[str] = None
    confidence_breakdown: Optional[ConfidenceBreakdown] = None

    # Address metadata
    matched_address: Optional[str] = None
    source: Optional[str] = None
    parsed: Optional[Dict[str, str]] = None

    # Assessor fields (populated when precision = parcel or address_point via assessor)
    apn: Optional[str] = None
    land_use: Optional[str] = None
    year_built: Optional[Any] = None
    sq_footage: Optional[float] = None
    net_av: Optional[float] = None

    # Property graph enrichment
    graph_context: Optional[GraphContext] = None

    # Raw resolver metadata (fuzzy scores, interpolation info, etc.)
    metadata: Optional[Dict[str, Any]] = None


# ── Reverse geocoding ────────────────────────────────────────────────────────

class ReverseResponse(BaseModel):
    """
    Reverse geocoding result.

    precision values follow the same taxonomy as forward geocoding, but
    are determined by spatial containment rather than address matching:
      parcel    — query point falls inside a parcel polygon
      structure — query point falls inside a building footprint
      address_point — within 50 m of an address point
      street_interpolated — 50–150 m from an address point
      street_centroid — > 150 m from any address point
    """
    query: Dict[str, float]

    precision: Optional[str] = None
    confidence: Optional[float] = None
    confidence_breakdown: Optional[ConfidenceBreakdown] = None

    nearest_address: Optional[str] = None
    address_distance_m: Optional[float] = None

    parcel: Optional[ParcelInfo] = None
    building: Optional[BuildingInfo] = None
    road: Optional[str] = None
    road_distance_m: Optional[float] = None

    graph_context: Optional[GraphContext] = None


# ── Suggest / autocomplete ───────────────────────────────────────────────────

class SuggestResponse(BaseModel):
    partial: str
    suggestions: List[str]


# ── Health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    address_count: int
    parcel_count: int
    building_count: int
    road_count: int
    place_count: int = 0
    graph_edges: int = 0


# ── Place search ─────────────────────────────────────────────────────────────

class PlaceGeocode(BaseModel):
    confidence: float
    precision: str
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
    matched_address: str = ""
    address_distance_m: Optional[float] = None
    apn: str = ""
    land_use: str = ""
    year_built: Optional[Any] = None
    sq_footage: Optional[float] = None
    net_av: Optional[float] = None
    in_parcel: bool = False
    graph_context: Optional[GraphContext] = None


class PlaceResult(BaseModel):
    node_id: str
    name: str
    category: Optional[str] = None
    lon: float
    lat: float
    match_score: float
    overture_confidence: float
    phone: Optional[str] = None
    website: Optional[str] = None
    geocode: Optional[PlaceGeocode] = None


class PlaceSearchResponse(BaseModel):
    query: str
    results: List[PlaceResult]
