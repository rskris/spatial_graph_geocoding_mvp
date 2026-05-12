"""
Multi-tier resolution waterfall for forward geocoding.

Tiers (in order of preference):
  1. Exact match on Overture address points          → ADDRESS_POINT  ceiling 0.90
  2. Exact match on parcel situs address             → ADDRESS_POINT  ceiling 0.90
  3. Fuzzy match on Overture address points (≥80)   → ADDRESS_POINT  scaled
  4. Fuzzy match on parcel situs (≥80)              → ADDRESS_POINT  scaled
  5. Road segment interpolation                      → STREET_INTERPOLATED 0.70
  6. Street centroid fallback                        → STREET_CENTROID     0.35

Precision is later upgraded by the graph enrichment step in geocoder.py:
  ADDRESS_POINT + graph → building confirmed → STRUCTURE (ceiling 0.95)
  STRUCTURE     + graph → parcel  confirmed → PARCEL    (ceiling 1.00)
"""
from __future__ import annotations

import re
from typing import List, Optional

from rapidfuzz import fuzz, process

from .indexer import GeocodingIndex
from .interpolator import StreetInterpolator
from .normalizer import ParsedAddress, normalize_road_name, extract_house_number
from .scorer import (
    ConfidenceBreakdown,
    GeocodingResult,
    PrecisionLevel,
    apply_match_quality,
    base_confidence,
    score_interpolation,
)
from .utils import haversine_m as _haversine_m  # noqa: F401 (re-export for back-compat)

_FUZZY_THRESHOLD = 80


def _numeric_house_score(query_num: str, candidate_num: str) -> float:
    """
    Score house number match: 1.0 for exact, decays for numeric distance.
    Returns 0.0 for non-numeric or very different numbers.
    """
    try:
        q = int(re.sub(r"\D", "", query_num))
        c = int(re.sub(r"\D", "", candidate_num))
    except (ValueError, TypeError):
        return 0.0
    if q == 0:
        return 0.0
    diff = abs(q - c)
    if diff == 0:
        return 1.0
    if diff <= 2:
        return 0.90
    if diff <= 10:
        return 0.75
    if diff <= 50:
        return 0.50
    if diff <= 200:
        return 0.25
    return 0.0


# ------------------------------------------------------------------
# Tier implementations
# ------------------------------------------------------------------

def _candidates_exact_address(parsed: ParsedAddress, index: GeocodingIndex) -> Optional[GeocodingResult]:
    """Tier 1: exact house number + road canonical on Overture address points."""
    candidates = index.address_index.candidates(parsed.road_canonical)
    if not candidates:
        return None
    for c in candidates:
        if c.get("house_number", "").lower() == parsed.house_number.lower():
            bd = ConfidenceBreakdown(
                base_score=base_confidence(PrecisionLevel.ADDRESS_POINT),
                match_quality=1.0,
            )
            return GeocodingResult(
                lon=c["lon"],
                lat=c["lat"],
                confidence=bd.final,
                precision=PrecisionLevel.ADDRESS_POINT,
                matched_address=c.get("raw_address", ""),
                source="overture_address",
                matched_node_id=c.get("node_id"),
                components={"house_number": c["house_number"], "road": c["road_raw"]},
                confidence_breakdown=bd,
            )
    return None


def _candidates_fuzzy_address(parsed: ParsedAddress, index: GeocodingIndex) -> Optional[GeocodingResult]:
    """Tier 3: fuzzy street name + numeric house-number scoring on Overture points."""
    candidates = index.address_index.candidates(parsed.road_canonical)

    if not candidates:
        all_streets = list(index.address_index._by_street.keys())
        if not all_streets:
            return None
        best_streets = process.extract(
            parsed.road_canonical, all_streets, scorer=fuzz.token_sort_ratio, limit=3
        )
        for street_name, score, _ in best_streets:
            if score < _FUZZY_THRESHOLD:
                break
            candidates.extend(index.address_index._by_street[street_name])

    if not candidates:
        return None

    best_conf = 0.0
    best_result: Optional[GeocodingResult] = None

    for c in candidates:
        street_score = fuzz.token_sort_ratio(parsed.road_canonical, c.get("road_canonical", ""))
        if street_score < _FUZZY_THRESHOLD:
            continue
        num_score = _numeric_house_score(parsed.house_number, c.get("house_number", ""))
        if num_score == 0:
            continue
        combined_score = street_score * num_score
        quality = combined_score / 100.0
        bd = ConfidenceBreakdown(
            base_score=base_confidence(PrecisionLevel.ADDRESS_POINT),
            match_quality=quality,
        )
        conf = bd.final
        if conf > best_conf:
            best_conf = conf
            best_result = GeocodingResult(
                lon=c["lon"],
                lat=c["lat"],
                confidence=conf,
                precision=PrecisionLevel.ADDRESS_POINT,
                matched_address=c.get("raw_address", ""),
                source="overture_address_fuzzy",
                matched_node_id=c.get("node_id"),
                metadata={"street_score": street_score, "num_score": num_score},
                components={"house_number": c["house_number"], "road": c["road_raw"]},
                confidence_breakdown=bd,
            )

    return best_result if best_conf > 0 else None


def _candidates_parcel_situs(parsed: ParsedAddress, index: GeocodingIndex) -> Optional[GeocodingResult]:
    """Tiers 2 & 4: match against parcel situs addresses."""
    if not index.parcel_index:
        return None

    candidates = list(index._parcel_by_street.get(parsed.road_canonical, []))

    if not candidates:
        all_parcel_streets = list(index._parcel_by_street.keys())
        if not all_parcel_streets:
            return None
        best_roads = process.extract(
            parsed.road_canonical, all_parcel_streets, scorer=fuzz.token_sort_ratio, limit=3
        )
        for road, score, _ in best_roads:
            if score < _FUZZY_THRESHOLD:
                break
            candidates.extend(index._parcel_by_street.get(road, []))

    if not candidates:
        return None

    best: Optional[dict] = None
    best_conf = 0.0
    best_bd: Optional[ConfidenceBreakdown] = None

    for c in candidates:
        street_score = fuzz.token_sort_ratio(parsed.road_canonical, c.get("road_canonical", ""))
        if street_score < _FUZZY_THRESHOLD:
            continue
        num_score = _numeric_house_score(parsed.house_number, c.get("house_number", ""))
        if num_score == 0:
            continue
        combined = street_score * num_score
        quality = combined / 100.0
        bd = ConfidenceBreakdown(
            base_score=base_confidence(PrecisionLevel.ADDRESS_POINT),
            match_quality=quality,
        )
        conf = bd.final
        if conf > best_conf:
            best_conf = conf
            best = c
            best_bd = bd

    if best is None or best_conf == 0:
        return None

    return GeocodingResult(
        lon=best["lon"],
        lat=best["lat"],
        confidence=best_conf,
        precision=PrecisionLevel.ADDRESS_POINT,
        matched_address=best.get("situs1", ""),
        source="sbc_assessor",
        matched_node_id=best.get("node_id"),
        apn=best.get("apn", ""),
        land_use=best.get("land_use", ""),
        year_built=best.get("year_built"),
        sq_footage=best.get("sq_footage"),
        net_av=best.get("net_av"),
        metadata={"match_quality": best_conf},
        confidence_breakdown=best_bd,
    )


def _interpolate(parsed: ParsedAddress, interpolator: StreetInterpolator) -> Optional[GeocodingResult]:
    """Tier 5: road interpolation."""
    result = interpolator.interpolate(parsed)
    if not result:
        return None

    interp_type = result.get("interpolation", "linear")
    base = base_confidence(PrecisionLevel.STREET_INTERPOLATED)
    adjusted = score_interpolation(base, interp_type)
    bd = ConfidenceBreakdown(base_score=adjusted, match_quality=1.0)

    return GeocodingResult(
        lon=result["lon"],
        lat=result["lat"],
        confidence=bd.final,
        precision=PrecisionLevel.STREET_INTERPOLATED,
        matched_address=f"{parsed.house_number} {parsed.road_canonical}",
        source="interpolation",
        metadata=result,
        confidence_breakdown=bd,
    )


def _street_centroid(parsed: ParsedAddress, interpolator: StreetInterpolator) -> Optional[GeocodingResult]:
    """Tier 6: street centroid."""
    result = interpolator.street_centroid(parsed.road_canonical)
    if not result:
        return None
    bd = ConfidenceBreakdown(
        base_score=base_confidence(PrecisionLevel.STREET_CENTROID),
        match_quality=1.0,
    )
    return GeocodingResult(
        lon=result["lon"],
        lat=result["lat"],
        confidence=bd.final,
        precision=PrecisionLevel.STREET_CENTROID,
        matched_address=parsed.road_canonical,
        source="street_centroid",
        metadata=result,
        confidence_breakdown=bd,
    )


# ------------------------------------------------------------------
# ForwardResolver
# ------------------------------------------------------------------

class ForwardResolver:
    """Runs the multi-tier resolution waterfall."""

    def __init__(self, index: GeocodingIndex, interpolator: StreetInterpolator):
        self.index = index
        self.interpolator = interpolator

    def resolve(self, parsed: ParsedAddress) -> Optional[GeocodingResult]:
        if not parsed.is_valid:
            return None

        # Tier 1: exact Overture address point
        r = _candidates_exact_address(parsed, self.index)
        if r:
            return r

        # Tier 2 + 4: parcel situs — call ONCE, reuse for both tiers
        parcel_result = _candidates_parcel_situs(parsed, self.index)
        if parcel_result and parcel_result.confidence >= base_confidence(PrecisionLevel.ADDRESS_POINT) * 0.95:
            return parcel_result   # Tier 2: high-quality exact parcel match

        # Tier 3: fuzzy Overture address
        r_fuzzy_addr = _candidates_fuzzy_address(parsed, self.index)

        # Best of tier 3 and the parcel result already computed above (Tier 4)
        candidates = [r for r in [r_fuzzy_addr, parcel_result] if r is not None]
        if candidates:
            best = max(candidates, key=lambda x: x.confidence)
            if best.confidence >= 0.5:
                return best

        # Tier 5: interpolation
        r = _interpolate(parsed, self.interpolator)
        if r:
            return r

        # Tier 6: street centroid
        return _street_centroid(parsed, self.interpolator)

    def resolve_many(self, parsed_list: List[ParsedAddress]) -> List[Optional[GeocodingResult]]:
        return [self.resolve(p) for p in parsed_list]
