#!/usr/bin/env python3
"""
SBC Geocoder CLI.

Usage:
    python geocode.py "123 State St Santa Barbara CA"
    python geocode.py --reverse 34.42 -119.70
    python geocode.py --suggest "123 State"
    python geocode.py --batch addresses.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from engine import SBCGeocoder


def main():
    parser = argparse.ArgumentParser(description="SBC Geocoding Engine CLI")
    parser.add_argument("query", nargs="?", help="Address to geocode")
    parser.add_argument("--reverse", nargs=2, metavar=("LAT", "LON"), help="Reverse geocode lat lon")
    parser.add_argument("--suggest", metavar="PARTIAL", help="Autocomplete partial address")
    parser.add_argument("--batch", metavar="FILE", help="Geocode addresses from a text file (one per line)")
    parser.add_argument("--data-dir", default="data/", help="Path to data directory")
    parser.add_argument("--pretty", action="store_true", default=True, help="Pretty-print JSON output")
    args = parser.parse_args()

    geocoder = SBCGeocoder(data_dir=args.data_dir).build()

    indent = 2 if args.pretty else None

    if args.reverse:
        lat, lon = float(args.reverse[0]), float(args.reverse[1])
        result = geocoder.reverse(lat=lat, lon=lon)
        print(json.dumps(result, indent=indent))

    elif args.suggest:
        suggestions = geocoder.suggest(args.suggest)
        print(json.dumps({"partial": args.suggest, "suggestions": suggestions}, indent=indent))

    elif args.batch:
        path = Path(args.batch)
        if not path.exists():
            print(f"File not found: {args.batch}", file=sys.stderr)
            sys.exit(1)
        addresses = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        results = geocoder.batch(addresses)
        for addr, r in zip(addresses, results):
            if r is None:
                print(json.dumps({"query": addr, "found": False}, indent=indent))
            else:
                print(json.dumps({**r, "found": True}, indent=indent))

    elif args.query:
        result = geocoder.geocode(args.query)
        if result is None:
            print(json.dumps({"query": args.query, "found": False}, indent=indent))
        else:
            print(json.dumps({**result, "found": True}, indent=indent))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
