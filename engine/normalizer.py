"""
Address normalization using libpostal for SBC geocoding.

libpostal parse_address returns component labels:
  house_number, road, city, state, postcode, unit, country, etc.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from postal.parser import parse_address

# Suffix expansions for canonical matching
_SUFFIX_MAP = {
    "st": "street", "ave": "avenue", "blvd": "boulevard", "rd": "road",
    "dr": "drive", "ln": "lane", "ct": "court", "pl": "place",
    "way": "way", "cir": "circle", "hwy": "highway", "fwy": "freeway",
    "pkwy": "parkway", "ter": "terrace", "trl": "trail", "expy": "expressway",
    "aly": "alley", "bnd": "bend", "brg": "bridge", "cv": "cove",
    "holw": "hollow", "lndg": "landing", "loop": "loop", "mews": "mews",
    "pass": "pass", "pt": "point", "ramp": "ramp", "run": "run",
    "sq": "square", "xing": "crossing", "xrd": "crossroad",
}

_DIR_MAP = {
    "n": "north", "s": "south", "e": "east", "w": "west",
    "ne": "northeast", "nw": "northwest", "se": "southeast", "sw": "southwest",
}

_NOISE = re.compile(r"[^\w\s]")
_MULTI_SPACE = re.compile(r"\s+")


@dataclass
class ParsedAddress:
    house_number: str = ""
    road: str = ""          # normalized road name (no suffix abbrev expansion)
    road_canonical: str = ""  # fully expanded form for matching
    unit: str = ""
    city: str = ""
    state: str = ""
    postcode: str = ""
    country: str = ""
    raw: str = ""

    @property
    def is_valid(self) -> bool:
        return bool(self.road)

    def key(self) -> str:
        """Lookup key: house_number + road_canonical."""
        return f"{self.house_number} {self.road_canonical}".strip().lower()

    def street_key(self) -> str:
        return self.road_canonical.lower()


def _expand_suffix(token: str) -> str:
    return _SUFFIX_MAP.get(token.lower(), token.lower())


def _expand_directional(token: str) -> str:
    return _DIR_MAP.get(token.lower(), token.lower())


def _canonicalize_road(road: str) -> str:
    """Expand abbreviations in road name for canonical matching."""
    tokens = road.lower().split()
    if not tokens:
        return road.lower()
    # First token may be a directional prefix
    result = []
    for i, tok in enumerate(tokens):
        tok_clean = _NOISE.sub("", tok)
        if i == 0 and tok_clean in _DIR_MAP:
            result.append(_DIR_MAP[tok_clean])
        elif i == len(tokens) - 1 and tok_clean in _SUFFIX_MAP:
            result.append(_SUFFIX_MAP[tok_clean])
        else:
            result.append(tok_clean)
    return " ".join(result)


def normalize(address: str) -> ParsedAddress:
    """Parse and normalize a free-form address string."""
    raw = address.strip()
    # parse_address returns [(value, label), ...] — invert to {label: value}
    components = {label: value for value, label in parse_address(raw)}

    road = components.get("road", "")
    road_canonical = _canonicalize_road(road) if road else ""

    return ParsedAddress(
        house_number=components.get("house_number", "").strip(),
        road=road.lower().strip(),
        road_canonical=road_canonical,
        unit=components.get("unit", "").strip(),
        city=components.get("city", "").lower().strip(),
        state=components.get("state", "").lower().strip(),
        postcode=components.get("postcode", "").strip(),
        country=components.get("country", "").lower().strip(),
        raw=raw,
    )


def extract_house_number(full_address: str) -> str:
    """Extract leading house number from a full address string like '123 Main St ...'."""
    m = re.match(r"^(\d+(?:-\d+)?(?:[A-Za-z])?)\b", full_address.strip())
    return m.group(1) if m else ""


def normalize_road_name(raw: str) -> str:
    """Normalize a road-only string (e.g., from a nodes parquet 'street' column)."""
    return _canonicalize_road(raw)
