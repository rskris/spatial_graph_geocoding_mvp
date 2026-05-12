"""
SBC Geocoding Engine — FastAPI application.

Start with:
    uvicorn api.main:app --reload --port 8090

Endpoints:
    GET  /health                — engine stats
    GET  /geocode?q=...         — forward geocode
    POST /batch                 — batch forward geocode (≤500)
    GET  /reverse?lat=&lon=     — reverse geocode
    GET  /suggest?q=...         — address autocomplete
    GET  /places/search?q=...   — place name fuzzy search
    GET  /places/suggest?q=...  — place name autocomplete
    GET  /parcel/{apn}/geometry — parcel polygon as GeoJSON
    GET  /building/{id}/geometry — building footprint as GeoJSON
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from shapely import wkb, wkt as swkt

from engine import SBCGeocoder
from .models import (
    BatchGeocodeRequest,
    GeocodeResponse,
    HealthResponse,
    PlaceSearchResponse,
    ReverseResponse,
    SuggestResponse,
)

DATA_DIR = Path(os.environ.get("GEOCODER_DATA_DIR", "data/"))
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

_geocoder: Optional[SBCGeocoder] = None
_parcels_df: Optional[pd.DataFrame] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _geocoder, _parcels_df
    _geocoder = SBCGeocoder(data_dir=DATA_DIR).build()
    _parcels_df = pd.read_parquet(DATA_DIR / "parcels.parquet")
    yield
    _geocoder = None
    _parcels_df = None


app = FastAPI(
    title="SBC Geocoding Engine",
    description=(
        "Advanced geocoder for Santa Barbara County.\n\n"
        "Integrates Overture Maps address points, SBC Assessor parcels, "
        "and a property graph to deliver confidence scores and four-tier "
        "precision (parcel → structure → address_point → street)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _geocoder_or_error() -> SBCGeocoder:
    if _geocoder is None:
        raise HTTPException(503, "Geocoder not ready")
    return _geocoder


def _geom_to_geojson(val) -> Optional[dict]:
    if val is None:
        return None
    try:
        if isinstance(val, (bytes, bytearray)):
            geom = wkb.loads(val)
        elif isinstance(val, str):
            geom = swkt.loads(val)
        else:
            geom = val
        return geom.__geo_interface__
    except Exception:
        return None


def _coerce_geocode_response(raw: dict) -> dict:
    """
    Pass-through: to_dict() methods already strip NaN/Inf.
    Kept as a thin wrapper so call sites need no changes.
    """
    return raw


# ── Core geocoding endpoints ─────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    """Engine health and index statistics."""
    g = _geocoder_or_error()
    idx = g._index
    place_count = len(g._places_df) if g._places_df is not None else 0
    graph_edges = 0
    if g._graph:
        graph_edges = (
            sum(len(v) for v in g._graph._addr_to_buildings.values())
            + len(g._graph._building_to_parcel)
            + sum(len(v) for v in g._graph._node_to_divisions.values())
        )
    return HealthResponse(
        status="ok",
        address_count=len(idx.address_index._meta) if idx.address_index else 0,
        parcel_count=len(idx.parcel_index._meta) if idx.parcel_index else 0,
        building_count=len(idx.building_index._meta) if idx.building_index else 0,
        road_count=len(idx.road_index._meta) if idx.road_index else 0,
        place_count=place_count,
        graph_edges=graph_edges,
    )


@app.get("/geocode", response_model=GeocodeResponse)
def geocode(q: str = Query(..., description="Address to geocode")):
    """
    Forward geocode a single address string.

    Returns confidence (0–1), precision level, a full confidence breakdown,
    and property-graph context (building, parcel, administrative divisions).
    """
    g = _geocoder_or_error()
    result = g.geocode(q)
    if result is None:
        return GeocodeResponse(query=q, found=False)
    clean = _coerce_geocode_response(result)
    return GeocodeResponse(found=True, **clean)


@app.post("/batch", response_model=List[GeocodeResponse])
def batch_geocode(req: BatchGeocodeRequest):
    """Geocode a list of addresses (max 500)."""
    if len(req.addresses) > 500:
        raise HTTPException(400, "Max 500 addresses per batch request")
    g = _geocoder_or_error()
    results = g.batch(req.addresses)
    out = []
    for addr, r in zip(req.addresses, results):
        if r is None:
            out.append(GeocodeResponse(query=addr, found=False))
        else:
            clean = _coerce_geocode_response(r)
            out.append(GeocodeResponse(found=True, **clean))
    return out


@app.get("/reverse", response_model=ReverseResponse)
def reverse(
    lat: float = Query(..., description="Latitude"),
    lon: float = Query(..., description="Longitude"),
):
    """
    Reverse geocode a lat/lon coordinate.

    Precision is determined by spatial containment:
      parcel    — point inside a parcel polygon
      structure — point inside a building footprint
      address_point — within 50 m of an address point
      street_interpolated — 50–150 m from an address point
      street_centroid — > 150 m from any address point
    """
    g = _geocoder_or_error()
    raw = g.reverse(lat=lat, lon=lon)
    clean = _coerce_geocode_response(raw)
    return ReverseResponse(**clean)


@app.get("/suggest", response_model=SuggestResponse)
def suggest(
    q: str = Query(..., description="Partial address for autocomplete"),
    limit: int = Query(10, ge=1, le=50),
):
    """Return address suggestions for a partial input."""
    g = _geocoder_or_error()
    suggestions = g.suggest(q, limit=limit)
    return SuggestResponse(partial=q, suggestions=suggestions)


@app.get("/places/search", response_model=PlaceSearchResponse)
def places_search(
    q: str = Query(..., description="Place name to search"),
    limit: int = Query(10, ge=1, le=50),
    category: str = Query("", description="Optional category filter"),
):
    """Fuzzy search Overture Places by name."""
    g = _geocoder_or_error()
    results = g.search_places(q, limit=limit, category=category)
    return PlaceSearchResponse(query=q, results=results)


@app.get("/places/suggest", response_model=SuggestResponse)
def places_suggest(
    q: str = Query(..., description="Partial place name"),
    limit: int = Query(8, ge=1, le=30),
):
    """Autocomplete suggestions for place names."""
    g = _geocoder_or_error()
    suggestions = g.suggest_places(q, limit=limit)
    return SuggestResponse(partial=q, suggestions=suggestions)


# ── Building count endpoint ──────────────────────────────────────────────────

@app.get("/buildings/count")
def buildings_count(
    lat: float = Query(..., description="Latitude"),
    lon: float = Query(..., description="Longitude"),
    radius: float = Query(250, ge=10, le=2000, description="Search radius in metres"),
):
    """Count buildings within `radius` metres of a lat/lon point."""
    import math
    from shapely.geometry import Point as SPoint

    g = _geocoder_or_error()
    if not g._index.building_index:
        return {"count": 0, "radius_m": radius}

    # Convert metres to approximate degrees for the buffer
    lat_rad = math.radians(lat)
    radius_deg = max(
        radius / 111_320,
        radius / (111_320 * math.cos(lat_rad) + 1e-9),
    )
    buf = SPoint(lon, lat).buffer(radius_deg)
    idxs = g._index.building_index._tree.query(buf, predicate="intersects")
    return {"count": int(len(idxs)), "radius_m": radius}


# ── Geometry endpoints ───────────────────────────────────────────────────────

@app.get("/parcel/{apn}/geometry")
def parcel_geometry(apn: str):
    """Return a parcel polygon as GeoJSON Feature."""
    if _parcels_df is None:
        raise HTTPException(503, "Data not ready")
    rows = _parcels_df[_parcels_df["APN"] == apn]
    if rows.empty:
        raise HTTPException(404, f"Parcel {apn} not found")
    row = rows.iloc[0]
    gj = _geom_to_geojson(row.get("geometry"))
    if gj is None:
        raise HTTPException(404, "No geometry for this parcel")
    return JSONResponse({
        "type": "Feature",
        "geometry": gj,
        "properties": {
            "apn": apn,
            "situs1": str(row.get("Situs1", "") or ""),
            "situs2": str(row.get("Situs2", "") or "").strip(),
            "land_use": str(row.get("LandUse", "") or ""),
            "acreage": row.get("Acreage"),
            "year_built": str(row.get("YearBuilt", "") or "").strip() or None,
            "sq_footage": row.get("SqFootage") if row.get("SqFootage") else None,
            "net_av": row.get("Net_AV") if row.get("Net_AV") else None,
        },
    })


@app.get("/building/{node_id}/geometry")
def building_geometry(node_id: str):
    """Return a building footprint as GeoJSON Feature."""
    g = _geocoder_or_error()
    nodes = g._index._nodes_df
    if nodes is None:
        raise HTTPException(503, "Data not ready")
    rows = nodes[(nodes["node_id"] == node_id) & (nodes["node_type"] == "Building")]
    if rows.empty:
        raise HTTPException(404, f"Building {node_id} not found")
    row = rows.iloc[0]
    gj = _geom_to_geojson(row.get("geometry_wkt"))
    if gj is None:
        raise HTTPException(404, "No geometry for this building")
    return JSONResponse({
        "type": "Feature",
        "geometry": gj,
        "properties": {
            "node_id": node_id,
            "height": row.get("height"),
            "num_floors": row.get("num_floors"),
            "subtype": row.get("subtype"),
        },
    })


# ── Frontend ─────────────────────────────────────────────────────────────────

@app.get("/")
def serve_index():
    index = FRONTEND_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "Frontend not built")
    return FileResponse(index)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
