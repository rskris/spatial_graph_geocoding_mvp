"""
Main SBC geocoding engine — public interface.

Usage:
    geocoder = SBCGeocoder(data_dir="data/").build()
    result = geocoder.geocode("123 State St Santa Barbara CA")
    result = geocoder.reverse(lat=34.42, lon=-119.70)
    results = geocoder.batch(["123 State St", "456 Milpas St"])
    suggestions = geocoder.suggest("123 State")

Precision levels returned (highest → lowest):
    parcel              — graph-confirmed link: address → building → parcel polygon
    structure           — graph-confirmed link: address → building footprint
    address_point       — matched Overture or Assessor address point
    street_interpolated — house number interpolated along road segment
    street_centroid     — street midpoint (number not found)
    postcode            — ZIP centroid
    unknown             — no match
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from rapidfuzz import fuzz, process

from .graph_index import PropertyGraphIndex
from .indexer import GeocodingIndex
from .interpolator import StreetInterpolator
from .normalizer import normalize
from .resolver import ForwardResolver
from .scorer import (
    ConfidenceBreakdown,
    GeocodingResult,
    PrecisionLevel,
    ReverseResult,
    base_confidence,
    compute_city_match,
)
from .utils import haversine_m as _haversine_m


class SBCGeocoder:
    """
    Santa Barbara County geocoding engine.

    Data layers used (in order of precision):
      1. Overture Maps address points      (159 k records)
      2. SBC Assessor parcel situs         (133 k records)
      3. Road segment interpolation        (43 k road segments)
      4. Building spatial index            (153 k buildings)
      5. Parcel polygon index              (133 k parcels)
      6. Property graph edges              (2.5 M edges)
    """

    def __init__(self, data_dir: str | Path = "data/"):
        self.data_dir = Path(data_dir)
        self._index: Optional[GeocodingIndex] = None
        self._interpolator: Optional[StreetInterpolator] = None
        self._resolver: Optional[ForwardResolver] = None
        self._graph: Optional[PropertyGraphIndex] = None
        self._places_df: Optional[pd.DataFrame] = None
        self._place_names: Optional[List[str]] = None
        self._built = False

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> "SBCGeocoder":
        """Build all spatial and graph indices. Call once at startup."""
        t0 = time.time()
        print("Building SBC geocoding engine...")

        self._index = GeocodingIndex(self.data_dir).build()

        print("Building street interpolation tables...")
        self._interpolator = StreetInterpolator()
        self._interpolator.build_from_address_index(self._index.address_index)

        print("Building place index...")
        self._build_place_index()

        self._graph = PropertyGraphIndex(self.data_dir).build()

        self._resolver = ForwardResolver(self._index, self._interpolator)
        self._geocode_location_cache: Dict[Tuple[float, float], dict] = {}
        self._built = True
        print(f"Engine ready in {time.time() - t0:.1f}s")
        return self

    def _build_place_index(self):
        nodes = self._index._nodes_df
        places = nodes[nodes["node_type"] == "Place"].copy()
        places = places.dropna(subset=["lon", "lat", "name"])

        def _extract_first(v):
            try:
                lst = json.loads(v) if isinstance(v, str) else v
                return lst[0] if lst else None
            except Exception:
                return None

        self._places_df = pd.DataFrame({
            "node_id": places["node_id"].values,
            "name": places["name"].values,
            "category": places["category"].fillna("").values,
            "lon": places["lon"].astype(float).values,
            "lat": places["lat"].astype(float).values,
            "confidence": places["confidence"].fillna(0).astype(float).values,
            "phone": places["phones"].apply(_extract_first).values,
            "website": places["websites"].apply(_extract_first).values,
        })
        self._place_names = self._places_df["name"].tolist()
        print(f"  Place index: {len(self._places_df)} places")

    # ------------------------------------------------------------------
    # Graph enrichment
    # ------------------------------------------------------------------

    def _enrich_with_graph(self, result: GeocodingResult, parsed_city: str = "") -> GeocodingResult:
        """
        After a spatial match, traverse graph edges to:
          - Upgrade precision: address_point → structure → parcel
          - Enrich with building / parcel / division metadata
          - Adjust confidence via city-division agreement
        """
        if not result.matched_node_id or not self._graph:
            return result

        ctx = self._graph.graph_context(result.matched_node_id)
        upgrade = ctx.get("precision_upgrade")

        # Determine upgraded precision level
        new_precision = result.precision
        if upgrade == "parcel" and result.precision in (
            PrecisionLevel.ADDRESS_POINT, PrecisionLevel.STRUCTURE
        ):
            new_precision = PrecisionLevel.PARCEL
        elif upgrade == "structure" and result.precision == PrecisionLevel.ADDRESS_POINT:
            new_precision = PrecisionLevel.STRUCTURE

        # Graph confirmation bonus
        graph_bonus = 0.0
        if new_precision == PrecisionLevel.PARCEL:
            graph_bonus = 0.07
        elif new_precision == PrecisionLevel.STRUCTURE:
            graph_bonus = 0.04

        # City/division agreement
        city_adj = compute_city_match(parsed_city, ctx.get("divisions", []))

        # Rebuild confidence breakdown with new factors
        old_bd = result.confidence_breakdown or ConfidenceBreakdown(
            base_score=result.confidence, match_quality=1.0
        )
        new_bd = ConfidenceBreakdown(
            base_score=base_confidence(new_precision),
            match_quality=old_bd.match_quality,
            graph_bonus=graph_bonus,
            city_match=city_adj,
        )

        # Carry assessor fields from parcel if not already set
        parcel = ctx.get("parcel")
        apn = result.apn
        land_use = result.land_use
        year_built = result.year_built
        sq_footage = result.sq_footage
        net_av = result.net_av
        if parcel and not apn:
            apn = parcel.get("apn", "")
            land_use = parcel.get("land_use", "")
            year_built = parcel.get("year_built")
            sq_footage = parcel.get("sq_footage")
            net_av = parcel.get("net_av")

        result.precision = new_precision
        result.confidence = new_bd.final
        result.confidence_breakdown = new_bd
        result.graph_context = ctx
        result.apn = apn
        result.land_use = land_use
        result.year_built = year_built
        result.sq_footage = sq_footage
        result.net_av = net_av
        return result

    # ------------------------------------------------------------------
    # Forward geocoding
    # ------------------------------------------------------------------

    def geocode(self, address: str) -> Optional[dict]:
        """
        Geocode a free-form address string.

        Returns a dict with:
          lon, lat, confidence, precision, confidence_breakdown,
          matched_address, source, graph_context,
          apn, land_use, year_built, sq_footage, net_av,
          parsed (address components), query.

        Returns None if no match found at any tier.
        """
        self._check_built()
        parsed = normalize(address)
        if not parsed.is_valid:
            return None

        result = self._resolver.resolve(parsed)
        if result is None:
            return None

        # Enrich via property graph
        result = self._enrich_with_graph(result, parsed_city=parsed.city)

        d = result.to_dict()
        d["query"] = address
        d["parsed"] = {
            "house_number": parsed.house_number,
            "road": parsed.road,
            "road_canonical": parsed.road_canonical,
            "city": parsed.city,
            "state": parsed.state,
            "postcode": parsed.postcode,
        }
        return d

    def batch(self, addresses: List[str]) -> List[Optional[dict]]:
        """Geocode a list of addresses. Returns results in the same order."""
        self._check_built()
        return [self.geocode(addr) for addr in addresses]

    # ------------------------------------------------------------------
    # Reverse geocoding
    # ------------------------------------------------------------------

    def reverse(self, lat: float, lon: float) -> dict:
        """
        Reverse geocode a coordinate.

        Precision and confidence are determined by spatial containment:
          - Inside a parcel polygon  → PARCEL     precision
          - Inside a building footprint → STRUCTURE precision
          - Within 50 m of address point → ADDRESS_POINT
          - Otherwise → STREET_CENTROID

        Also returns nearest address, road, building, parcel metadata,
        and graph-context enrichment (divisions, linked building/parcel).
        """
        self._check_built()
        result = ReverseResult(lon=lon, lat=lat)

        # ── Nearest address point ───────────────────────────────────────
        addr_meta = self._index.address_index.nearest_point(lon, lat)
        addr_dist = float("inf")
        if addr_meta:
            addr_dist = _haversine_m(lon, lat, addr_meta["lon"], addr_meta["lat"])
            result.nearest_address = addr_meta.get("raw_address", "")
            result.address_distance_m = round(addr_dist, 1)
            result.matched_node_id = addr_meta.get("node_id")

        # ── Parcel containment (most authoritative) ─────────────────────
        in_parcel = False
        if self._index.parcel_index:
            containing = self._index.parcel_index.containing(lon, lat)
            if containing:
                p = containing[0]
                in_parcel = True
                result.parcel = {
                    "apn": p.get("apn", ""),
                    "situs1": p.get("situs1", ""),
                    "situs2": p.get("situs2", ""),
                    "land_use": p.get("land_use", ""),
                    "acreage": p.get("acreage"),
                    "year_built": p.get("year_built"),
                    "sq_footage": p.get("sq_footage"),
                    "net_av": p.get("net_av"),
                    "containment": True,
                }
            else:
                near = self._index.parcel_index.nearest(lon, lat, k=1)
                if near:
                    p = near[0]
                    dist = _haversine_m(lon, lat, p["lon"], p["lat"])
                    result.parcel = {**p, "distance_m": round(dist, 1), "containment": False}

        # ── Building containment ────────────────────────────────────────
        in_building = False
        if self._index.building_index:
            containing = self._index.building_index.containing(lon, lat)
            if containing:
                b = containing[0]
                in_building = True
                result.building = {**b, "containment": True}
            else:
                near = self._index.building_index.nearest(lon, lat, k=1)
                if near:
                    b = near[0]
                    dist = _haversine_m(lon, lat, b["lon"], b["lat"])
                    result.building = {**b, "distance_m": round(dist, 1), "containment": False}

        # ── Nearest named road ──────────────────────────────────────────
        if self._index.road_index:
            from shapely.geometry import Point as SPoint
            pt = SPoint(lon, lat)
            near_roads = self._index.road_index.nearest(lon, lat, k=10)
            for r in near_roads:
                if not r.get("name"):
                    continue
                road_geom = r.get("geometry")
                if road_geom:
                    closest = road_geom.interpolate(road_geom.project(pt))
                    dist = _haversine_m(lon, lat, closest.x, closest.y)
                    result.road = r.get("name", "")
                    result.road_distance_m = round(dist, 1)
                    break

        # ── Precision + confidence for reverse result ───────────────────
        precision, bd = self._score_reverse(
            addr_dist=addr_dist,
            in_parcel=in_parcel,
            in_building=in_building,
        )
        result.precision = precision
        result.confidence = bd.final
        result.confidence_breakdown = bd

        # ── Graph context enrichment ────────────────────────────────────
        if result.matched_node_id and self._graph:
            ctx = self._graph.graph_context(result.matched_node_id)
            result.graph_context = ctx

            # If graph gives us better parcel info, prefer it
            if ctx.get("parcel") and (result.parcel is None or not result.parcel.get("containment")):
                g_parcel = ctx["parcel"]
                if result.parcel is None or not result.parcel.get("containment"):
                    result.parcel = result.parcel or {}
                    result.parcel.update({
                        k: v for k, v in g_parcel.items()
                        if k not in ("node_id",) and result.parcel.get(k) is None
                    })

        return result.to_dict()

    def _score_reverse(
        self,
        addr_dist: float,
        in_parcel: bool,
        in_building: bool,
    ) -> tuple[PrecisionLevel, ConfidenceBreakdown]:
        """
        Determine precision and confidence for a reverse geocode result.

        Precision is set by the strongest spatial signal:
          in_parcel   → PARCEL      (most authoritative — legally defined boundary)
          in_building → STRUCTURE   (physical footprint)
          addr ≤ 50 m → ADDRESS_POINT
          addr ≤ 150 m → STREET_INTERPOLATED
          else        → STREET_CENTROID
        """
        if in_parcel:
            precision = PrecisionLevel.PARCEL
            # Confidence adjusts slightly with how close the nearest address is
            if addr_dist <= 30:
                quality = 1.0
            elif addr_dist <= 100:
                quality = 0.95
            else:
                quality = 0.85
            bd = ConfidenceBreakdown(
                base_score=base_confidence(PrecisionLevel.PARCEL),
                match_quality=quality,
                graph_bonus=0.0,
            )

        elif in_building:
            precision = PrecisionLevel.STRUCTURE
            if addr_dist <= 20:
                quality = 1.0
            elif addr_dist <= 80:
                quality = 0.95
            else:
                quality = 0.85
            bd = ConfidenceBreakdown(
                base_score=base_confidence(PrecisionLevel.STRUCTURE),
                match_quality=quality,
            )

        elif addr_dist <= 50:
            precision = PrecisionLevel.ADDRESS_POINT
            # Linear interpolation: 0 m → 1.0, 50 m → 0.75
            quality = max(0.75, 1.0 - (addr_dist / 50) * 0.25)
            bd = ConfidenceBreakdown(
                base_score=base_confidence(PrecisionLevel.ADDRESS_POINT),
                match_quality=quality,
            )

        elif addr_dist <= 150:
            precision = PrecisionLevel.STREET_INTERPOLATED
            quality = max(0.5, 1.0 - (addr_dist - 50) / 200)
            bd = ConfidenceBreakdown(
                base_score=base_confidence(PrecisionLevel.STREET_INTERPOLATED),
                match_quality=quality,
            )

        else:
            precision = PrecisionLevel.STREET_CENTROID
            bd = ConfidenceBreakdown(
                base_score=base_confidence(PrecisionLevel.STREET_CENTROID),
                match_quality=1.0,
            )

        return precision, bd

    # ------------------------------------------------------------------
    # Autocomplete / suggest
    # ------------------------------------------------------------------

    def suggest(self, partial: str, limit: int = 10) -> List[str]:
        """
        Return address suggestions for a partial input (search-as-you-type).

        Uses a pre-sorted bisect index for O(log n) prefix lookups, falling
        back to a bail-early scan for contains matches.  >1 000× faster than
        the previous full-scan over 159 k records.
        """
        self._check_built()
        partial_lower = partial.lower().strip()
        if len(partial_lower) < 2:
            return []
        return self._index.address_index.prefix_suggest(partial_lower, limit)

    # ------------------------------------------------------------------
    # Place search
    # ------------------------------------------------------------------

    def search_places(self, query: str, limit: int = 10, category: str = "") -> List[dict]:
        """
        Fuzzy search Overture Places by name.

        Optimised: category filter applied before the expensive _geocode_location
        calls, so we avoid geocoding candidates that would be filtered out anyway.
        """
        self._check_built()
        q = query.strip()
        if not q or self._places_df is None:
            return []

        matches = process.extract(
            q,
            self._place_names,
            scorer=fuzz.token_set_ratio,
            limit=min(limit * 4, 80),
        )

        results = []
        seen_ids = set()
        cat_lower = category.lower() if category else ""

        for name, score, idx in matches:
            if score < 40:
                continue
            row = self._places_df.iloc[idx]
            node_id = row["node_id"]
            if node_id in seen_ids:
                continue
            # Filter BEFORE the geocode call (avoids 24 ms × skipped candidates)
            if cat_lower and cat_lower not in str(row["category"]).lower():
                continue
            seen_ids.add(node_id)
            lon_f, lat_f = float(row["lon"]), float(row["lat"])
            geocode = self._geocode_location(lon_f, lat_f)   # cached
            results.append({
                "node_id": node_id,
                "name": name,
                "category": str(row["category"]) if row["category"] else None,
                "lon": lon_f,
                "lat": lat_f,
                "match_score": round(score / 100, 4),
                "overture_confidence": round(float(row["confidence"]), 4),
                "phone": row["phone"] if row["phone"] and str(row["phone"]) != "nan" else None,
                "website": row["website"] if row["website"] and str(row["website"]) != "nan" else None,
                "geocode": geocode,
            })

        results.sort(key=lambda r: (-r["match_score"], -r["geocode"]["confidence"]))
        return results[:limit]

    def suggest_places(self, partial: str, limit: int = 8) -> List[str]:
        """Return unique place name suggestions for a partial query."""
        self._check_built()
        p = partial.lower().strip()
        if len(p) < 2 or self._places_df is None:
            return []
        seen: set = set()
        starts: list = []
        contains: list = []
        for name in self._place_names:
            nl = name.lower()
            if name in seen:
                continue
            if p in nl:
                seen.add(name)
                if nl.startswith(p):
                    starts.append(name)
                else:
                    contains.append(name)
        starts.sort()
        contains.sort()
        return (starts + contains)[:limit]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _geocode_location(self, lon: float, lat: float) -> dict:
        """
        Score a known lat/lon against the full precision/confidence scheme.

        Results are cached keyed on coordinates rounded to 4 dp (~11 m grid),
        so repeated calls for nearby place locations avoid redundant spatial
        queries (saves ~24 ms per cache hit).
        """
        cache_key = (round(lon, 4), round(lat, 4))
        if cache_key in self._geocode_location_cache:
            return self._geocode_location_cache[cache_key]

        result = self._geocode_location_uncached(lon, lat)
        self._geocode_location_cache[cache_key] = result
        return result

    def _geocode_location_uncached(self, lon: float, lat: float) -> dict:
        """Internal: compute geocode_location without cache."""
        from .utils import clean_float as _clean

        addr_meta = self._index.address_index.nearest_point(lon, lat)
        addr_dist = (
            _haversine_m(lon, lat, addr_meta["lon"], addr_meta["lat"])
            if addr_meta else float("inf")
        )

        in_parcel = False
        parcel_info = None
        if self._index.parcel_index:
            containing = self._index.parcel_index.containing(lon, lat)
            if containing:
                parcel_info = containing[0]
                in_parcel = True
            else:
                near = self._index.parcel_index.nearest(lon, lat, k=1)
                if near:
                    parcel_info = near[0]

        in_building = False
        if self._index.building_index:
            containing = self._index.building_index.containing(lon, lat)
            in_building = bool(containing)

        precision, bd = self._score_reverse(addr_dist, in_parcel, in_building)

        # Graph enrichment for place node location
        ctx = None
        if addr_meta and addr_meta.get("node_id") and self._graph:
            ctx = self._graph.graph_context(addr_meta["node_id"])
            upgrade = ctx.get("precision_upgrade")
            if upgrade == "parcel" and precision == PrecisionLevel.ADDRESS_POINT:
                precision = PrecisionLevel.PARCEL
                bd = ConfidenceBreakdown(
                    base_score=base_confidence(PrecisionLevel.PARCEL),
                    match_quality=bd.match_quality,
                    graph_bonus=0.05,
                )
            elif upgrade == "structure" and precision == PrecisionLevel.ADDRESS_POINT:
                precision = PrecisionLevel.STRUCTURE
                bd = ConfidenceBreakdown(
                    base_score=base_confidence(PrecisionLevel.STRUCTURE),
                    match_quality=bd.match_quality,
                    graph_bonus=0.03,
                )

        return {
            "confidence": bd.final,
            "precision": precision.value,
            "confidence_breakdown": bd.to_dict(),
            "matched_address": addr_meta.get("raw_address", "") if addr_meta else "",
            "address_distance_m": round(addr_dist, 1) if addr_dist != float("inf") else None,
            "apn": parcel_info.get("apn", "") if parcel_info else "",
            "land_use": parcel_info.get("land_use", "") if parcel_info else "",
            "year_built": _clean(parcel_info.get("year_built")) if parcel_info else None,
            "sq_footage": _clean(parcel_info.get("sq_footage")) if parcel_info else None,
            "net_av": _clean(parcel_info.get("net_av")) if parcel_info else None,
            "in_parcel": in_parcel,
            "graph_context": ctx,
        }

    def _check_built(self):
        if not self._built:
            raise RuntimeError("Call .build() before using the geocoder.")
