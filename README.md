# Spatial Graph Geocoding MVP

> A production-grade, property-graph-aware geocoding engine for **Santa Barbara County, California** — combining Overture Maps open geospatial data, SBC Assessor parcel records, and a rich property graph to deliver confidence-scored, precision-classified forward and reverse geocoding.

---

## Area of Interest

This engine is purpose-built for **Santa Barbara County, California** — a geographically diverse region spanning:

- Dense urban cores (Santa Barbara city, Santa Maria, Lompoc)
- Coastal communities (Carpinteria, Goleta, Montecito, Summerland)
- University campus (UC Santa Barbara)
- Agricultural and rural areas (Santa Ynez Valley, Los Padres National Forest foothills)
- Unincorporated communities and ranches

The county presents a challenging geocoding problem: street grids shift from dense urban blocks to rural routes with sparse or non-sequential address numbering, making it an ideal testbed for a graph-augmented geocoding approach that goes beyond simple string matching.

---

## Objective

Standard geocoders treat address resolution as a string-matching problem against a flat address database. This project takes a fundamentally different approach:

**Every geocoded result is grounded in a property graph** — a network of spatially linked entities (addresses, buildings, parcels, places, and administrative divisions) connected by typed relationships. This graph is traversed at query time to:

1. **Upgrade precision** — an address-point match confirmed by a graph path through a building to a parcel polygon is promoted to `parcel` precision (the highest tier), not just `address_point`
2. **Enrich results** — each result carries the full graph context: linked building footprint, assessor parcel metadata, and administrative division membership
3. **Score confidence** — confidence is decomposed into transparent, explainable factors rather than a single opaque number

The result is a geocoder that understands *why* it matched, not just *what* it matched.

---

## Data Sources

| Source | Records | Description |
|---|---|---|
| **Overture Maps** — Address layer | 159,942 | Precise point-located street addresses with house numbers, street names, postcodes |
| **Overture Maps** — Building layer | 153,075 | Building footprint polygons with height, floor count, subtype |
| **Overture Maps** — Place layer | 20,878 | Points of interest: businesses, amenities, landmarks |
| **Overture Maps** — Division layer | 98 | Administrative boundaries: county, cities, localities |
| **SBC Assessor** — Parcel layer | 133,255 | Parcel polygons with APN, situs address, land use, assessed value, year built, sq footage |
| **Overture Maps** — Road layer | 43,294 | Road segment geometries for interpolation fallback |

All data is stored as **Apache Parquet** files in the `data/` directory and loaded into in-memory spatial indices at startup.

---

## Property Graph Model

The engine builds and traverses a **property graph** with five node types and five edge types:

### Node Types

| Type | Count | Key Attributes |
|---|---|---|
| `Address` | 159,942 | house_number, street, postcode, lon, lat |
| `Building` | 153,075 | geometry (polygon), height, num_floors, subtype |
| `Parcel` | 133,255 | APN, situs1, situs2, land_use, acreage, year_built, sq_footage, net_av |
| `Place` | 20,878 | name, category, confidence, phones, websites |
| `Division` | 98 | name, subtype (county/locality), admin_level |

### Edge Types

| Relationship | Count | Meaning |
|---|---|---|
| `HAS_ADDRESS` | 157,535 | Building → Address (spatial nearest-neighbour join) |
| `ON_PARCEL` | 363,173 | Building → Parcel (spatial containment) |
| `IN_DIVISION` | 2,045,949 | Address/Building → Division (point-in-polygon) |
| `IN_BUILDING` | 11,244 | Place → Building (containment or nearest) |
| `PART_OF` | 98 | Division → Division (administrative hierarchy) |

**Total: 467,248 nodes · 2,577,999 edges**

### Graph Traversal at Query Time

```
Query address
     │
     ▼
Address node (matched by text)
     │  ◄── reverse HAS_ADDRESS edge
     ▼
Building node  ──── STRUCTURE precision
     │  ◄── ON_PARCEL edge
     ▼
Parcel node    ──── PARCEL precision (highest)
     │
     ├── IN_DIVISION ──► Division: "Santa Barbara"
     └── IN_DIVISION ──► Division: "Santa Barbara County"
```

---

## Precision Taxonomy

Results are classified into six precision levels, from highest to lowest:

| Level | Meaning | Confidence ceiling | Trigger |
|---|---|---|---|
| `parcel` | Graph-confirmed: address → building → parcel polygon | **1.00** | ON_PARCEL edge traversal succeeds |
| `structure` | Graph-confirmed: address → building footprint | **0.95** | HAS_ADDRESS edge traversal succeeds |
| `address_point` | Matched Overture / Assessor address point | **0.90** | Tier 1–4 string match |
| `street_interpolated` | House number interpolated along road segment | **0.70** | Interpolation fallback |
| `street_centroid` | Street midpoint (number not found) | **0.35** | Centroid fallback |
| `postcode` | ZIP-code centroid | **0.20** | Last resort |

---

## Confidence Scoring

Every result carries a transparent `confidence_breakdown`:

```json
{
  "confidence": 0.97,
  "confidence_breakdown": {
    "base_score": 1.00,
    "match_quality": 0.90,
    "graph_bonus": 0.07,
    "city_match": 0.03,
    "final": 0.97
  }
}
```

| Factor | Range | Meaning |
|---|---|---|
| `base_score` | 0.20–1.00 | Ceiling for the matched precision level |
| `match_quality` | 0.0–1.0 | Fuzzy match quality: 1.0 = exact, lower for typos / number distance |
| `graph_bonus` | 0.0–0.07 | +0.07 for graph-confirmed parcel; +0.04 for confirmed structure |
| `city_match` | −0.05–0.03 | +0.03 if queried city matches division; −0.05 if mismatched |

---

## Architecture

```
spatial_graph_geocoding_mvp/
│
├── engine/                     # Core geocoding library
│   ├── __init__.py             # Exports SBCGeocoder
│   ├── geocoder.py             # Main public interface: geocode(), reverse(), batch(), suggest()
│   ├── graph_index.py          # Property graph traversal — vectorised, disk-cached
│   ├── indexer.py              # Spatial indices: STRtree over addresses, buildings, parcels, roads
│   ├── resolver.py             # 6-tier forward resolution waterfall
│   ├── interpolator.py         # Street-segment address interpolation
│   ├── normalizer.py           # Address parsing via libpostal
│   ├── scorer.py               # PrecisionLevel enum, ConfidenceBreakdown, GeocodingResult
│   └── utils.py                # Shared haversine, float cleaning utilities
│
├── api/                        # FastAPI application
│   ├── main.py                 # All HTTP endpoints + lifespan index build
│   └── models.py               # Pydantic request/response schemas
│
├── frontend/
│   └── index.html              # Single-file Leaflet map UI (no build step)
│
├── data/                       # Parquet data files (not in source control)
│   ├── nodes.parquet           # 467k graph nodes
│   ├── edges.parquet           # 2.5M graph edges
│   ├── parcels.parquet         # 133k SBC Assessor parcel polygons
│   ├── roads_raw.parquet       # 43k Overture road segments
│   └── .cache/                 # Auto-generated graph index cache (warm restart)
│
├── geocode.py                  # CLI entry point
├── requirements.txt
├── advanced_improvements_reco.md  # Detailed ML/algorithmic improvement roadmap
└── README.md
```

### Resolution Waterfall (Forward Geocoding)

```
Input: free-form address string
         │
         ▼ libpostal parse
    ParsedAddress {house_number, road_canonical, city, postcode}
         │
   ┌─────┴──────────────────────────────────┐
   │ Tier 1  Exact Overture address match   │  confidence 1.00 × match_quality
   │ Tier 2  Exact parcel situs match       │  confidence 0.90 × match_quality
   │ Tier 3  Fuzzy Overture address (≥ 80)  │  confidence scaled by fuzzy score
   │ Tier 4  Fuzzy parcel situs (≥ 80)      │  confidence scaled by fuzzy score
   │ Tier 5  Road segment interpolation     │  confidence 0.70
   │ Tier 6  Street centroid fallback       │  confidence 0.35
   └─────────────────────────────────────────┘
         │
         ▼ graph enrichment (graph_index.py)
    Walk address → building → parcel
    Upgrade precision level
    Adjust confidence (graph_bonus, city_match)
    Attach graph_context {building, parcel, divisions}
         │
         ▼
    GeocodingResult (lon, lat, precision, confidence, graph_context, …)
```

---

## Key Capabilities

### Forward Geocoding
- **Exact matching** against 159k Overture address points and 133k Assessor situs addresses
- **Fuzzy matching** with rapidfuzz token-sort ratio; separate scoring for street name (fuzzy) and house number (numeric distance)
- **Graph-upgraded precision** — 86% of self-geocode tests return `parcel` precision
- **Batch endpoint** — up to 500 addresses per request

### Reverse Geocoding
- **Parcel containment** — point-in-polygon test against 133k parcel polygons (highest authority)
- **Building containment** — point-in-footprint test against 153k building geometries
- **Nearest road** — closest named road with projected distance in metres
- **Full graph context** — divisions, linked building and parcel metadata

### Place Search
- **Fuzzy name search** across 20k Overture Places (token-set ratio)
- Each result includes geocoding precision + confidence for its location
- Category filter support

### Buildings Nearby
- Count of buildings within a configurable radius (10 m – 2 km) of any geocoded point
- Exposed as `GET /buildings/count?lat=&lon=&radius=` with sub-millisecond response

### Autocomplete / Suggest
- **Bisect-indexed prefix search** over 159k address strings — O(log n), <0.01 ms for prefix matches
- Bail-early contains scan for non-prefix queries
- Separate place name autocomplete endpoint

---

## API Reference

All endpoints served at `http://localhost:8090`.

### Core Geocoding

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/geocode?q={address}` | Forward geocode a single address string |
| `POST` | `/batch` | Forward geocode up to 500 addresses (JSON body) |
| `GET` | `/reverse?lat={lat}&lon={lon}` | Reverse geocode a coordinate |
| `GET` | `/suggest?q={partial}&limit={n}` | Address autocomplete (search-as-you-type) |

### Places

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/places/search?q={name}&limit={n}&category={cat}` | Fuzzy place name search |
| `GET` | `/places/suggest?q={partial}&limit={n}` | Place name autocomplete |

### Spatial Context

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/buildings/count?lat=&lon=&radius={m}` | Building count within radius in metres |
| `GET` | `/parcel/{apn}/geometry` | Parcel polygon as GeoJSON Feature |
| `GET` | `/building/{node_id}/geometry` | Building footprint as GeoJSON Feature |

### System

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Index sizes, graph edge count, status |
| `GET` | `/` | Interactive Leaflet map UI |

### Example Response — Forward Geocode

```json
{
  "query": "1027 E Stowell Rd Santa Maria CA",
  "found": true,
  "lon": -120.4198976,
  "lat": 34.9387872,
  "precision": "parcel",
  "confidence": 1.0,
  "confidence_breakdown": {
    "base_score": 1.0,
    "match_quality": 1.0,
    "graph_bonus": 0.07,
    "city_match": 0.03,
    "final": 1.0
  },
  "matched_address": "1027 E STOWELL RD, SANTA MARIA, CA, 93454",
  "source": "overture_address",
  "apn": "125-200-020",
  "land_use": "SERVICE STATIONS",
  "net_av": 1386950.0,
  "graph_context": {
    "building": {
      "node_id": "f4e9be28-bd50-47f5-9c4f-75259f316d7c",
      "height": 3.65,
      "subtype": ""
    },
    "parcel": {
      "apn": "125-200-020",
      "situs1": "1027 E STOWELL RD",
      "situs2": "SANTA MARIA, CA 93454",
      "land_use": "SERVICE STATIONS",
      "acreage": 0.99,
      "net_av": 1386950.0
    },
    "divisions": [
      { "name": "Santa Barbara County", "subtype": "county", "admin_level": 2.0 },
      { "name": "Santa Maria", "subtype": "locality" }
    ],
    "precision_upgrade": "parcel"
  },
  "parsed": {
    "house_number": "1027",
    "road": "e stowell rd",
    "road_canonical": "east stowell road",
    "city": "santa maria",
    "state": "ca",
    "postcode": ""
  }
}
```

---

## Interactive Frontend

The frontend is a **zero-dependency, single-file Leaflet application** served directly from the API at `http://localhost:8090/`. No build step is required.

### Forward Tab
- Address input with live autocomplete
- Precision badge (colour-coded by tier) and animated confidence bar
- Confidence breakdown display
- Parsed address components
- Parcel details (APN, land use, assessed value, year built, sq footage)
- **Buildings nearby pill** — live count with adjustable radius (100 m / 250 m / 500 m / 1 km)
- Map marker + uncertainty radius ring + parcel polygon overlay

### Reverse Tab
- Lat/lon input or **click anywhere on the map**
- Precision badge and confidence score for the reverse result
- Nearest address with distance in metres
- Parcel section (containing or nearest with distance)
- Building footprint section (height, floors)
- Nearest road name and distance
- **Buildings nearby pill** (same adjustable radius as forward tab)

### Places Tab
- Fuzzy place name search across 20k Overture POIs
- Each result card shows: name match %, geocoding confidence bar + precision badge, matched address, parcel details
- Map markers colour-coded by geocoding confidence
- Click any card to zoom and draw the parcel polygon

### Status Bar
Displays live index sizes: addresses · parcels · buildings · places · graph edges

---

## Performance

### Startup

| Condition | Time |
|---|---|
| Cold start (no cache) | ~19 s |
| Warm restart (graph cache hit) | ~9 s |
| Graph index alone — cold | ~7 s |
| Graph index alone — cached | **< 0.3 s** |

The graph adjacency dictionaries are automatically cached to `data/.cache/graph_{hash}.pkl` on first build and reloaded on subsequent restarts. The cache is invalidated automatically if `nodes.parquet` or `edges.parquet` change.

### Query Latency

| Operation | Latency |
|---|---|
| Forward geocode (exact match) | ~0.03 ms |
| Forward geocode (fuzzy match) | ~1–3 ms |
| Reverse geocode | ~1.4 ms |
| Address autocomplete | < 0.01 ms (prefix) / ~9 ms (contains) |
| Place search (10 results) | ~16 ms |
| Buildings count (any radius) | < 1 ms |

### Index Sizes (in-memory)

| Index | Type | Entries |
|---|---|---|
| Address lookup dict | `{road_canonical: [records]}` | 159,942 addresses / 3,943 streets |
| Address STRtree | Point geometries | 159,942 |
| Building STRtree | Polygon geometries | 153,075 |
| Parcel STRtree | Polygon geometries | 133,255 |
| Road STRtree | LineString geometries | 43,294 |
| Graph: addr→buildings | `{addr_id: [bldg_ids]}` | 157,535 entries |
| Graph: bldg→parcel | `{bldg_id: parcel_id}` | 328,589 entries |
| Graph: node→divisions | `{node_id: [div_ids]}` | 313,017 entries |

---

## Installation

### Prerequisites

**libpostal** — C library for address parsing (required):

```bash
# macOS
brew install libpostal

# Ubuntu / Debian
sudo apt-get install libpostal-dev
```

**pypostal** — Python bindings for libpostal:

```bash
CFLAGS="-I/opt/homebrew/include" LDFLAGS="-L/opt/homebrew/lib" \
  pip install git+https://github.com/openvenues/pypostal
```

### Python dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` covers: `fastapi`, `uvicorn`, `pydantic`, `pandas`, `geopandas`, `shapely ≥ 2.0`, `pyarrow`, `rapidfuzz`, `rtree`, `numpy`, `requests`.

### Data files

Place the following Parquet files in the `data/` directory:

```
data/
├── nodes.parquet       # property graph nodes  (467k rows)
├── edges.parquet       # property graph edges  (2.5M rows)
├── parcels.parquet     # SBC Assessor parcels  (133k rows)
└── roads_raw.parquet   # Overture road segments (43k rows)
```

These are generated by the Santa Barbara property graph build pipeline (`sb_property_graph/`).

---

## Running the Engine

### API server (recommended)

```bash
cd /Users/rskris/dev_projects/spatial_graph_geocoding_mvp
uvicorn api.main:app --port 8090
```

Open `http://localhost:8090/` for the interactive map UI.  
API docs available at `http://localhost:8090/docs` (Swagger) and `http://localhost:8090/redoc`.

### CLI

```bash
# Forward geocode
python geocode.py "1027 E Stowell Rd Santa Maria CA"

# Reverse geocode
python geocode.py --reverse 34.4208 -119.6982

# Autocomplete suggestions
python geocode.py --suggest "1027 E Stowell"

# Batch geocode from file (one address per line)
python geocode.py --batch addresses.txt

# Custom data directory
python geocode.py --data-dir /path/to/data "123 State St"
```

### Python library

```python
from engine import SBCGeocoder

geocoder = SBCGeocoder(data_dir="data/").build()

# Forward
result = geocoder.geocode("1027 E Stowell Rd Santa Maria CA")
print(result["precision"], result["confidence"])     # parcel  1.0

# Reverse
result = geocoder.reverse(lat=34.4208, lon=-119.6982)
print(result["precision"], result["nearest_address"])

# Batch
results = geocoder.batch(["123 State St SB", "456 Milpas St SB"])

# Autocomplete
suggestions = geocoder.suggest("1027 E Stowell", limit=5)

# Place search
places = geocoder.search_places("coffee", limit=10, category="food_and_drink")
```

---

## Engine Optimisations

The following performance improvements have been implemented over the initial build:

| Area | Technique | Gain |
|---|---|---|
| Graph edge loading | `pandas.groupby` replacing `iterrows` over 2.5M rows | 10× faster |
| Node metadata extraction | Vectorised DataFrame column ops | 34× faster |
| Graph index warm restart | Pickle cache keyed on parquet file mtime | **96× faster** (28 s → 0.3 s) |
| Geometry parsing | `shapely.from_wkt/wkb` batch vectorisation | 5–10× faster |
| Single-nearest lookup | `STRtree.nearest()` replacing buffer+sort pattern | 4× faster |
| Address autocomplete | Pre-sorted bisect index replacing full scan | >1,000× faster |
| Place search | Coordinate-keyed `_geocode_location` cache | 29× faster (464 ms → 16 ms) |
| Duplicate resolver call | Single `_candidates_parcel_situs` call per query | Eliminates redundant work |
| NaN cleaning | Single pass in `to_dict()` — removed API-layer re-clean | Eliminates redundant pass |
| Shared utilities | `engine/utils.py` — deduplicates haversine across modules | Code quality |

---

## Roadmap

Detailed specifications for all planned improvements are in [`advanced_improvements_reco.md`](advanced_improvements_reco.md).

### Diagnostic baseline (from 500-address self-geocode test)

| Metric | Current |
|---|---|
| Parcel-precision rate | 86% |
| No-match rate | 6.8% |
| Interpolation median error | 547 m |
| Interpolation p90 error | 8,925 m |

### Planned improvements (priority order)

| # | Improvement | Expected impact |
|---|---|---|
| 1 | **HDBSCAN + Gaussian Process interpolation** | Median interpolation error 547 m → ~50 m |
| 2 | **Isotonic regression confidence calibration** | Confidence becomes a true probability estimate |
| 3 | **H3 hexagonal spatial indexing** | O(1) building counts; density-aware confidence |
| 4 | **Node2Vec embeddings + FAISS ANN** | No-match rate 6.8% → < 1%; typo-robust matching |
| 5 | **Louvain community detection** | Neighbourhood-level disambiguation; new `/neighbourhood` endpoint |

---

## Related Projects

| Project | Description |
|---|---|
| `sb_property_graph/` | Builds the property graph from raw Overture + Assessor data. Run before this engine. |
| `sb_property_graph_c2g/` | City2Graph integration variant |
| `sierra_madre_property_graph/` | Sister project applying the same graph model to Sierra Madre |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Address parsing | libpostal (C) + pypostal |
| Fuzzy matching | rapidfuzz (Rust-backed) |
| Spatial indexing | Shapely 2.x STRtree (GEOS) |
| Geometry I/O | GeoPandas, PyArrow, Shapely |
| API | FastAPI + Pydantic v2 + Uvicorn |
| Frontend | Leaflet.js + OpenStreetMap (no build step) |
| Data | Apache Parquet via pandas |
| Graph | Property graph (nodes + edges parquet); NetworkX for export |

---

*Santa Barbara County, California · Overture Maps + SBC Assessor · v2.0.0*
