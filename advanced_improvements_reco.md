# Advanced Improvements — SBC Geocoding Engine

> Generated: 2026-05-11  
> Based on empirical analysis of the live engine against 500 self-geocoded address samples.

---

## Diagnostic Baseline

Before recommending improvements, a 500-address self-geocode test (feeding exact address strings from the database back through the engine) revealed four concrete failure modes:

| Failure mode | Measurement |
|---|---|
| No-match rate on known addresses | **6.8%** (34 / 500) |
| Interpolation median positional error | **547 m** |
| Interpolation p90 positional error | **8,925 m** |
| Interpolation max positional error | **12,426 m** |
| `structure` precision firings | **0** (despite 157 k HAS_ADDRESS graph edges) |
| Confidence calibration | Heuristic — not trained against real accuracy |

Precision distribution across the 500 samples:

| Precision tier | Count | Avg confidence |
|---|---|---|
| `parcel` | 430 (86%) | 0.996 |
| `none` (no match) | 34 (6.8%) | — |
| `street_interpolated` | 17 (3.4%) | 0.550 |
| `address_point` | 15 (3.0%) | 0.838 |
| `street_centroid` | 4 (0.8%) | 0.350 |
| `structure` | 0 | — |

These four failure modes directly motivate the five improvement options below.

---

## Priority Ranking

| # | Option | Primary failure addressed | Effort estimate |
|---|---|---|---|
| 1 | HDBSCAN + Gaussian Process interpolation | Interpolation error 547 m median / 12 km max | 2–3 days |
| 2 | Isotonic regression confidence calibration | Uncalibrated confidence scores | 1 day |
| 3 | H3 hexagonal spatial indexing | O(n) building count; no density signal | 1–2 days |
| 4 | Node2Vec + FAISS ANN address matching | 6.8% no-match on exact known addresses | 1–2 weeks |
| 5 | Louvain community detection for neighbourhood context | Neighbourhood disambiguation; city-match signal quality | 2–3 days |

---

## Option 1 — HDBSCAN Address Clustering + Gaussian Process Interpolation

**Addresses:** Interpolation error (median 547 m, p90 8.9 km, max 12.4 km)

### Problem

The current `StreetInterpolator` makes two assumptions that are both wrong for real streets:

1. Address points are uniformly distributed along a straight line between the min and max known house numbers.
2. All points on a street belong to a single contiguous segment.

In practice, Santa Barbara County streets branch, loop, skip large ranges, and have cul-de-sacs, dead-end spurs, and even/odd sides. Linear interpolation between house numbers 1 and 9999 with a gap in the middle produces kilometre-scale errors for any address in that gap.

### Solution — HDBSCAN clustering

**HDBSCAN** (Hierarchical Density-Based Spatial Clustering of Applications with Noise) clusters address points per street without requiring a predetermined number of clusters. It automatically separates:

- **Separate block segments** (e.g., 100–199, 1200–1299 on the same named street)
- **Even and odd sides** of a street (which can be spatially separated)
- **Cul-de-sacs and spurs** from the main carriageway
- **Noise/outlier points** (misgeocoded address points in the source data)

Each cluster becomes an independent interpolation domain. A query address number is routed to the cluster whose range brackets it most tightly, before any interpolation occurs.

```python
from hdbscan import HDBSCAN
import numpy as np

class ClusteredStreetSegmenter:
    def fit(self, house_numbers: np.ndarray, coords: np.ndarray):
        # Cluster in (house_number, lon, lat) space with normalised scales
        features = np.column_stack([
            house_numbers / house_numbers.ptp(),   # normalise number range to [0,1]
            coords[:, 0] * 111_320,                # lon → metres
            coords[:, 1] * 111_320,                # lat → metres
        ])
        labels = HDBSCAN(min_cluster_size=3, min_samples=2).fit_predict(features)
        # Group points into per-cluster tables
        self.clusters = {}
        for label in set(labels):
            if label == -1:
                continue   # noise
            mask = labels == label
            self.clusters[label] = {
                "numbers": house_numbers[mask],
                "coords":  coords[mask],
                "range":   (house_numbers[mask].min(), house_numbers[mask].max()),
            }

    def route(self, number: int) -> dict | None:
        """Return the cluster whose number range most tightly brackets `number`."""
        best = None
        best_gap = float("inf")
        for cl in self.clusters.values():
            lo, hi = cl["range"]
            if lo <= number <= hi:
                gap = min(number - lo, hi - number)
                if gap < best_gap:
                    best_gap = gap
                    best = cl
        return best
```

### Solution — Gaussian Process interpolation

Within each cluster, **Gaussian Process (GP) regression** with a Matérn-3/2 kernel replaces the linear interpolator. A GP models the house-number → (lon, lat) mapping as a draw from a stochastic process, fitting the training points exactly and extrapolating with increasing uncertainty away from known data.

The key advantage: the GP outputs both a **mean position** and a **standard deviation**, which maps directly onto `ConfidenceBreakdown.graph_bonus` — streets with dense, evenly-spaced training points get tight intervals; sparse streets get wide ones. This replaces the flat 0.70 confidence ceiling that every interpolated result currently receives.

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

class GPStreetInterpolator:
    def fit(self, house_numbers: np.ndarray, coords: np.ndarray):
        """
        house_numbers : shape (n,)      — integer address numbers
        coords        : shape (n, 2)    — (lon, lat) pairs
        """
        kernel = Matern(length_scale=50, nu=1.5) + WhiteKernel(noise_level=1e-5)
        self.gp_lon = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2)
        self.gp_lat = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2)
        X = house_numbers.reshape(-1, 1)
        self.gp_lon.fit(X, coords[:, 0])
        self.gp_lat.fit(X, coords[:, 1])
        self.n_train = len(house_numbers)

    def predict(self, number: int) -> dict:
        X = np.array([[number]])
        lon_mean, lon_std = self.gp_lon.predict(X, return_std=True)
        lat_mean, lat_std = self.gp_lat.predict(X, return_std=True)
        # Convert std from degrees to approximate metres
        uncertainty_m = float(max(lon_std[0], lat_std[0]) * 111_320)
        return {
            "lon": float(lon_mean[0]),
            "lat": float(lat_mean[0]),
            "uncertainty_m": uncertainty_m,
            "interpolation": "gaussian_process",
            "n_train": self.n_train,
        }
```

**Expected accuracy improvement:**

| Metric | Before (linear) | After (GP + HDBSCAN) |
|---|---|---|
| Median error | 547 m | ~30–80 m (estimated) |
| p90 error | 8,925 m | ~200–400 m |
| Confidence at street tier | Flat 0.70 | Calibrated 0.45–0.75 |

**Key dependencies:** `hdbscan` (pip), `scikit-learn` ≥ 1.0 (already likely installed)

---

## Option 2 — Isotonic Regression Confidence Calibration

**Addresses:** Uncalibrated confidence scores

### Problem

Current confidence values are heuristic ceilings scaled by fuzzy match quality. A result with confidence 0.90 has no empirical meaning — it does not imply "90% chance the position is within X metres of the true location." This makes the confidence field decorative rather than useful for downstream decision-making.

### Solution

**Isotonic regression** (a non-parametric monotone calibration method) maps raw heuristic scores to empirical accuracy frequencies. Unlike Platt scaling (sigmoid), isotonic regression makes no distributional assumptions and handles the non-linear relationship between raw score and actual accuracy.

**Training data construction** is free — the self-geocode test already produces it. For each of the 159k address points in the database, geocode its own `raw_address` string, record the raw confidence score, and compute a binary label: `within_50m = haversine(result, true) < 50`.

```python
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
import numpy as np

class ConfidenceCalibrator:
    def fit(self, raw_scores: np.ndarray, within_threshold: np.ndarray):
        """
        raw_scores       : heuristic confidence from the geocoder (0–1)
        within_threshold : binary — did the result land within the accuracy threshold?
        """
        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.calibrator.fit(raw_scores, within_threshold)

    def calibrate(self, raw_score: float) -> float:
        return float(self.calibrator.predict([raw_score])[0])

    def calibration_report(self, raw_scores, within_threshold):
        """Visualise calibration before and after."""
        frac_pos_before, mean_pred_before = calibration_curve(
            within_threshold, raw_scores, n_bins=10)
        calibrated = self.calibrator.predict(raw_scores)
        frac_pos_after, mean_pred_after = calibration_curve(
            within_threshold, calibrated, n_bins=10)
        return {
            "before": list(zip(mean_pred_before.tolist(), frac_pos_before.tolist())),
            "after":  list(zip(mean_pred_after.tolist(), frac_pos_after.tolist())),
        }
```

**Integration point:** wrap `GeocodingResult.confidence` and `ReverseResult.confidence` at the `SBCGeocoder` level before returning. The calibrator is serialised alongside the other indices and reloaded on startup.

**Training pipeline:**

```bash
# One-off: generate training pairs
python3 scripts/build_calibration_dataset.py   # self-geocode 159k addresses
python3 scripts/fit_calibrator.py              # fit IsotonicRegression, save to data/calibrator.pkl
```

**Expected outcome:** Confidence becomes a true probability estimate. A result with calibrated score 0.85 means empirically ~85% of such results land within the chosen threshold (50 m recommended for this dataset).

---

## Option 3 — H3 Hexagonal Spatial Indexing

**Addresses:** O(n) building count queries; no spatial density signal; missing neighbourhood context

### Problem

The current `buildings/count` endpoint queries the STRtree with a degree-radius buffer, which is O(k) where k is the number of building candidates within the buffer. For large radii (1 km) in dense areas this processes thousands of candidates. More importantly, there is no pre-computed density map — every building count query recomputes from scratch.

Separately, the engine has no concept of "how dense is this area?", which would be a strong signal for confidence adjustment (a `street_centroid` result in downtown Santa Barbara is more suspicious than the same result in rural Los Padres).

### Solution

**Uber's H3** library tessellates the globe into a hierarchical hexagonal grid at 16 resolution levels. Hexagons are preferred over squares because they have equal distances to all six neighbours (no diagonal bias) and aggregate naturally up the hierarchy.

Recommended resolutions for this use case:

| Resolution | Cell edge | Approx area | Use |
|---|---|---|---|
| 10 | 66 m | ~15,000 m² | Block-level (building index) |
| 8 | 461 m | ~737,000 m² | Neighbourhood density |
| 6 | 3.2 km | ~36 km² | City-district context |

**At build time** — pre-bin all buildings and address points into H3 cells:

```python
import h3

# Pre-bin buildings (resolution 10 ≈ one city block)
building_by_cell: dict[str, list] = defaultdict(list)
for bldg in building_meta:
    cell = h3.latlng_to_cell(bldg["lat"], bldg["lon"], resolution=10)
    building_by_cell[cell].append(bldg)

# Pre-compute density per resolution-8 cell
density_by_neighbourhood: dict[str, int] = {}
for cell10, bldgs in building_by_cell.items():
    cell8 = h3.cell_to_parent(cell10, resolution=8)
    density_by_neighbourhood[cell8] = density_by_neighbourhood.get(cell8, 0) + len(bldgs)
```

**At query time** — building count becomes O(k_rings) where k_rings is typically 1–4:

```python
def buildings_in_radius_h3(lat: float, lon: float, radius_m: float) -> int:
    center = h3.latlng_to_cell(lat, lon, resolution=10)
    k = max(1, round(radius_m / 66))        # 66 m ≈ cell edge at resolution 10
    cells = h3.grid_disk(center, k)
    return sum(len(building_by_cell.get(c, [])) for c in cells)

def neighbourhood_density(lat: float, lon: float) -> int:
    """Buildings per km² in the surrounding neighbourhood."""
    cell8 = h3.latlng_to_cell(lat, lon, resolution=8)
    count = density_by_neighbourhood.get(cell8, 0)
    return count   # divide by 0.737 km² for density per km²
```

**Confidence integration:** add a density penalty to `ConfidenceBreakdown` for low-precision results in dense areas:

```python
density = geocoder._h3_index.neighbourhood_density(lat, lon)
density_penalty = -0.05 if (density > 500 and precision == "street_centroid") else 0.0
```

**New API endpoint:** `GET /h3/cell?lat=&lon=&resolution=10` — returns cell ID, building count, and density, enabling the frontend map to render a hex-grid density overlay.

**Key dependency:** `h3` (pip install h3, pure Python bindings)

---

## Option 4 — Node2Vec Graph Embeddings + FAISS Approximate Nearest Neighbour

**Addresses:** 6.8% no-match rate on exact known addresses; typo/abbreviation robustness; disambiguation

### Problem

The 6.8% no-match rate on exact address strings means the engine cannot locate 1 in 15 addresses that it already has data for. The root cause is string normalisation: libpostal parses certain address formats in ways the engine's canonical lookup doesn't anticipate, causing the exact-match lookups (Tiers 1–2) to miss and the fuzzy matcher (rapidfuzz token_sort_ratio) to fall below the 80-point threshold.

Fuzzy string matching also has a fundamental ceiling: it operates on character n-grams and cannot handle semantic variants ("Del Playa" vs "DP", "Old Town" vs "downtown Goleta"), landmark names embedded in addresses, or cases where word order differs significantly.

### Solution — Node2Vec

**Node2Vec** learns a dense vector embedding for every node in the property graph using biased random walks. The key property: **nodes that are structurally close in the graph receive geometrically similar embeddings**.

This means:
- An Address node for "123 State St" will be close in embedding space to its linked Building, its Parcel, nearby Address nodes on the same block, and the Division node for "Santa Barbara".
- "State Street" and "State St" will embed similarly because they share the same graph neighbourhood (same set of buildings, same parcel connections, same division).

The embeddings are learned unsupervised — no labelled pairs needed.

```python
from nodevectors import Node2Vec       # pip install nodevectors (wraps pecanpy)
import networkx as nx

def build_address_embeddings(nodes_df, edges_df, dim=128, walk_length=80, num_walks=10):
    G = nx.Graph()
    G.add_nodes_from(nodes_df["node_id"])
    G.add_edges_from(zip(edges_df["src_id"], edges_df["dst_id"]))

    n2v = Node2Vec(
        n_components=dim,
        walklen=walk_length,
        epochs=num_walks,
        return_weight=1.0,      # p — return parameter
        neighbor_weight=0.5,    # q — in-out parameter (< 1 = DFS, explores structure)
        threads=8,
    )
    n2v.fit(G)
    return n2v   # n2v.predict(node_id) → 128-dim vector
```

**Build time estimate:** Node2Vec on 467k nodes, 2.5M edges ≈ 10–20 minutes (one-off, parallelised). The embedding matrix (~230 MB at 128 dim × 467k nodes × float32) is serialised to `data/node2vec_embeddings.npy`.

### Solution — FAISS ANN index

**FAISS** (Meta AI) indexes the 159k address node embeddings for sub-millisecond approximate nearest neighbour (ANN) search. A query address string is projected into the embedding space via a lightweight MLP trained on (parsed_components → node_id) pairs, then FAISS retrieves the k nearest address embeddings.

```python
import faiss
import numpy as np

class FAISSAddressIndex:
    def build(self, addr_embeddings: np.ndarray, addr_node_ids: list[str]):
        """
        addr_embeddings : shape (n_addresses, dim) — Node2Vec embeddings for Address nodes
        addr_node_ids   : corresponding node IDs
        """
        dim = addr_embeddings.shape[1]
        # IVF index: fast approximate search, ~2% recall loss vs exact
        quantiser = faiss.IndexFlatL2(dim)
        self.index = faiss.IndexIVFFlat(quantiser, dim, n_lists=256)
        self.index.train(addr_embeddings)
        self.index.add(addr_embeddings)
        self.node_ids = addr_node_ids

    def search(self, query_embedding: np.ndarray, k: int = 10) -> list[str]:
        distances, indices = self.index.search(query_embedding.reshape(1, -1), k)
        return [self.node_ids[i] for i in indices[0] if i >= 0]
```

**Integration into the resolver waterfall:**

```
Tier 0 (new): FAISS ANN search → top-k candidates by embedding similarity
Tier 1: Exact string match on top-k candidates (fast filter)
Tiers 2–6: Existing waterfall on remaining candidates
```

The FAISS tier runs in <1 ms and sidesteps all normalisation edge cases. The 6.8% no-match rate is expected to drop to <1%.

**Additional benefit — disambiguation:** Embedding-based retrieval naturally clusters same-name streets in different areas. "State Street" in Santa Barbara and "State Street" in Santa Maria will have different embeddings because their graph neighbourhoods (buildings, parcels, divisions) are different.

**Key dependencies:** `nodevectors` (or `pecanpy`, `gensim`), `faiss-cpu` (pip)

---

## Option 5 — Louvain Community Detection for Neighbourhood Context

**Addresses:** Neighbourhood disambiguation; richer `city_match` signal; new `/neighbourhood` endpoint

### Problem

The `city_match` factor in `ConfidenceBreakdown` currently checks whether the queried city name appears in the matched node's division list — a coarse binary signal. It also relies entirely on the administrative divisions that Overture Maps has encoded, which may not reflect functional neighbourhoods (e.g., "The Mesa", "Eastside", "Funk Zone" in Santa Barbara are locally significant but not administrative divisions).

### Solution

**The Louvain algorithm** is an unsupervised community detection method that partitions a graph by maximising modularity — the fraction of edges that fall within communities versus what would be expected by chance. On the property graph, communities correspond naturally to:

- City blocks (tight clusters of Address ↔ Building ↔ Parcel nodes)
- Neighbourhoods (looser clusters sharing Division nodes)
- Commercial corridors (Place nodes clustered by category + geographic proximity)

```python
import community as community_louvain   # pip install python-louvain
import networkx as nx

def detect_communities(nodes_df, edges_df, resolution=1.0):
    """
    resolution > 1.0 → more, smaller communities (blocks)
    resolution < 1.0 → fewer, larger communities (districts)
    """
    G = nx.Graph()
    G.add_nodes_from(nodes_df["node_id"])
    # Weight edges by type: ON_PARCEL and HAS_ADDRESS are strong spatial signals
    weights = {"ON_PARCEL": 3.0, "HAS_ADDRESS": 2.0, "IN_DIVISION": 0.5, "IN_BUILDING": 2.5}
    for _, row in edges_df.iterrows():
        w = weights.get(row["rel_type"], 1.0)
        G.add_edge(row["src_id"], row["dst_id"], weight=w)

    partition = community_louvain.best_partition(G, resolution=resolution)
    # partition: {node_id: community_int}
    return partition
```

**Build time:** Louvain on 467k nodes converges in ~2–5 minutes. The partition dict (~3 MB) is stored alongside the graph index cache.

**Integration into geocoding:**

1. **Richer `city_match`:** Instead of checking division names, check community overlap. If the query community (derived from the raw query's lat/lon prior or first-stage candidate) matches the result's community → positive adjustment.

2. **New confidence factor:** `community_consistency` — whether the matched address, its building, its parcel, and any nearby places all fall in the same detected community. High consistency → higher confidence.

3. **New `/neighbourhood` API endpoint:** Returns the detected community for any lat/lon, labelled with the most common Division names within it.

```python
# Example response for GET /neighbourhood?lat=34.4208&lon=-119.6982
{
  "community_id": 1847,
  "representative_name": "Downtown Santa Barbara",   # most common division name in community
  "divisions": ["Santa Barbara", "Santa Barbara County"],
  "building_count": 312,
  "address_count": 489,
  "centroid": {"lat": 34.4196, "lon": -119.6985}
}
```

**Expected outcome:** More nuanced neighbourhood disambiguation, especially for streets that share names across areas of the county. The Louvain communities also provide a foundation for Option 4 (Node2Vec) — using community membership as a node feature during embedding training significantly improves embedding quality.

**Key dependency:** `python-louvain` (pip install python-louvain) or `leidenalg` (pip) for the faster Leiden variant

---

## Implementation Notes

### Dependency additions

```text
# requirements_advanced.txt
hdbscan>=0.8.33
scikit-learn>=1.3
h3>=3.7
faiss-cpu>=1.7       # or faiss-gpu if CUDA available
nodevectors>=0.2     # Node2Vec implementation
python-louvain>=0.16 # or leidenalg>=0.10
```

### Suggested build pipeline (one-off, offline)

```
scripts/
├── 01_build_calibration_dataset.py   # self-geocode 159k addresses, write CSV
├── 02_fit_calibrator.py              # fit isotonic regression, save pkl
├── 03_build_hdbscan_clusters.py      # cluster per-street address points, save pkl
├── 04_fit_gp_interpolators.py        # fit GP per cluster, save pkl
├── 05_run_node2vec.py                # learn graph embeddings, save npy
├── 06_build_faiss_index.py           # build FAISS IVF index, save index file
├── 07_detect_communities.py          # Louvain partition, save pkl
└── 08_build_h3_index.py              # bin buildings into H3 cells, save pkl
```

### Recommended sequencing

Run options in priority order. Each is independently deployable — the engine degrades gracefully to the existing waterfall if any advanced component is absent.

Option 2 (calibration) and Option 3 (H3) can ship in a day each with no model training. Option 1 (GP interpolation) requires running the cluster-fit pipeline offline but is otherwise a drop-in replacement for `StreetInterpolator`. Options 4 and 5 require the full offline build pipeline but provide the largest long-term quality gains.

---

*Engine version at time of writing: v2.0.0 (graph-aware, 4-tier precision)*  
*Data: Overture Maps + SBC Assessor · 467k nodes · 2.5M edges · 159k address points*
