#!/usr/bin/env python3

# netcontroller -- live speech-to-text and callsign matching for ham radio nets
# Copyright (C) 2026 Michelle Michaels
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

"""Save a shared CalTopo map as a course overlay for the dashboard map.

    python tools/fetch_caltopo.py https://caltopo.com/m/ABC123 --out course.geojson

then point `aprs.course_file` at the result. The dashboard draws it under the
live APRS positions: the course, its sectors, medical and water stations, and
whatever else the event's map carries, each folder a layer that can be
switched on and off.

Fetched once and saved, rather than read live, on purpose. The course does not
change on race morning, and the dashboard should not stop drawing it because
CalTopo is slow or the venue's internet is down. Re-run this if the event's map
is edited.

Only what the dashboard draws is kept -- title, folder, colour, a short plain
description, geometry. CalTopo's account ids and edit history are dropped.

The output is event data, not code: keep it out of the repository. An event map
can carry things like police posts that were shared with the volunteers, not
with the internet.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

API = "https://caltopo.com/api/v1/map/{id}/since/0"
USER_AGENT = "netcontroller/0.1 (+https://github.com/shnikees/netcontroller)"

HIDDEN_BY_DEFAULT = {"seattle pd", "full mps", "half mps", "course marshals"}
"""Folders drawn only when switched on: dozens of markers each, useful to
look up and clutter the rest of the time."""


def map_id(url_or_id: str) -> str:
    """"https://caltopo.com/m/DAQS8S7" or just "DAQS8S7"."""
    found = re.search(r"/m/([A-Za-z0-9]+)", url_or_id)
    if found:
        return found.group(1)
    if re.fullmatch(r"[A-Za-z0-9]+", url_or_id):
        return url_or_id
    raise SystemExit(f"Not a CalTopo map link or id: {url_or_id!r}")


def fetch(mid: str) -> dict:
    request = urllib.request.Request(API.format(id=mid), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _colour(value) -> str:
    text = str(value or "").strip().lstrip("#")
    return f"#{text.lower()}" if re.fullmatch(r"[0-9a-fA-F]{6}", text) else ""


def _plain(text) -> str:
    """CalTopo descriptions can be HTML; keep a short line of plain text."""
    words = html.unescape(re.sub(r"<[^>]+>", " ", str(text or "")))
    words = re.sub(r"\s+", " ", words).strip()
    return "" if words.lower().endswith("empty") else words[:160]


def _geometry(geometry: dict | None) -> dict | None:
    """Drop CalTopo's extra elevation/time values: Leaflet wants [lng, lat]."""
    if not geometry:
        return None
    kind, coords = geometry.get("type"), geometry.get("coordinates")
    if kind == "Point":
        return {"type": "Point", "coordinates": [round(coords[0], 6), round(coords[1], 6)]}
    if kind == "LineString":
        return {"type": "LineString",
                "coordinates": [[round(c[0], 6), round(c[1], 6)] for c in coords]}
    if kind == "Polygon":
        return {"type": "Polygon",
                "coordinates": [[[round(c[0], 6), round(c[1], 6)] for c in ring] for ring in coords]}
    return None


def convert(raw: dict) -> dict:
    """CalTopo's map state to a plain GeoJSON FeatureCollection with layers."""
    features = raw["result"]["state"]["features"]
    folders = {
        f["id"]: f["properties"].get("title", "")
        for f in features
        if f["properties"].get("class") == "Folder"
    }
    out = []
    for feature in features:
        props = feature.get("properties", {})
        kind = props.get("class")
        if kind not in {"Marker", "Shape"}:
            continue
        geometry = _geometry(feature.get("geometry"))
        if geometry is None:
            continue
        folder = folders.get(props.get("folderId", ""), "")
        layer = folder or ("Course" if kind == "Shape" else "Landmarks")
        title = str(props.get("title", "")).strip()
        if folder.lower() == "sectors" and len(title) <= 2:
            title = f"Area {title}"
        out.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "title": title,
                "layer": layer,
                "colour": _colour(props.get("stroke") or props.get("marker-color")),
                "description": _plain(props.get("description")),
                "weight": props.get("stroke-width") or None,
            },
        })
    layers = sorted({f["properties"]["layer"] for f in out})
    return {
        "type": "FeatureCollection",
        "features": out,
        "layers": [{"name": name, "visible": name.lower() not in HIDDEN_BY_DEFAULT}
                   for name in layers],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("map", help="CalTopo map link (https://caltopo.com/m/...) or id")
    parser.add_argument("--out", default="course.geojson")
    args = parser.parse_args()

    collection = convert(fetch(map_id(args.map)))
    Path(args.out).write_text(json.dumps(collection), encoding="utf-8")
    counts: dict[str, int] = {}
    for feature in collection["features"]:
        counts[feature["properties"]["layer"]] = counts.get(feature["properties"]["layer"], 0) + 1
    print(f"Wrote {args.out}: {len(collection['features'])} features")
    for layer in collection["layers"]:
        shown = "" if layer["visible"] else "  (off until switched on)"
        print(f"  {layer['name']:18} {counts[layer['name']]:4d}{shown}")
    print("\nSet aprs.course_file to this path. Keep it out of the repository.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
