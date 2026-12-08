"""Fetch the Beijing municipal boundary and its districts as GeoJSON.

The boundary is OSM relation 912940; the data are ODbL. Uses
Nominatim (/lookup for the boundary, /search for the districts) with
polygon simplification, one request per second (usage policy).
Writes web/public/data/beijing_boundary.geojson and districts.geojson.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

NOMINATIM = "https://nominatim.openstreetmap.org/lookup"
BEIJING_RELATION = 912940
USER_AGENT = "AirSense-Beijing/0.1 (MEC E 594 course project)"


def lookup(
    osm_ids: list[str], threshold: float, session: requests.Session
) -> list[dict]:
    r = session.get(
        NOMINATIM,
        params={
            "osm_ids": ",".join(osm_ids),
            "format": "json",
            "polygon_geojson": 1,
            "polygon_threshold": threshold,
        },
        headers={"User-Agent": USER_AGENT},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


DISTRICTS = [  # the 16 districts of Beijing municipality 
    ("东城区", "Dongcheng"),
    ("西城区", "Xicheng"),
    ("朝阳区", "Chaoyang"),
    ("丰台区", "Fengtai"),
    ("石景山区", "Shijingshan"),
    ("海淀区", "Haidian"),
    ("门头沟区", "Mentougou"),
    ("房山区", "Fangshan"),
    ("通州区", "Tongzhou"),
    ("顺义区", "Shunyi"),
    ("昌平区", "Changping"),
    ("大兴区", "Daxing"),
    ("怀柔区", "Huairou"),
    ("平谷区", "Pinggu"),
    ("密云区", "Miyun"),
    ("延庆区", "Yanqing"),
]


def search_district(
    name: str, threshold: float, session: requests.Session
) -> dict | None:
    r = session.get(
        "https://nominatim.openstreetmap.org/search",
        params={
            "q": f"{name}, 北京市",
            "format": "json",
            "polygon_geojson": 1,
            "polygon_threshold": threshold,
            "limit": 5,
        },
        headers={"User-Agent": USER_AGENT},
        timeout=120,
    )
    r.raise_for_status()
    for item in r.json():
        if (
            item.get("osm_type") == "relation"
            and item.get("class") == "boundary"
        ):
            return item
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="web/public/data")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.002,
        help="Nominatim polygon simplification (degrees)",
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        beijing = lookup([f"R{BEIJING_RELATION}"], args.threshold, session)[0]
        boundary = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "name": "北京市",
                        "name_en": "Beijing",
                        "osm_id": BEIJING_RELATION,
                        "source": "OpenStreetMap contributors, ODbL",
                    },
                    "geometry": beijing["geojson"],
                }
            ],
        }
        (out / "beijing_boundary.geojson").write_text(
            json.dumps(boundary, ensure_ascii=False), encoding="utf-8"
        )
        print(
            "boundary:",
            beijing["display_name"],
            beijing["geojson"]["type"],
            f"bbox {beijing['boundingbox']}",
        )
        time.sleep(1.5)
        features = []
        for name_zh, name_en in DISTRICTS:
            time.sleep(1.5)
            item = search_district(name_zh, args.threshold, session)
            if item is None:
                print("not found:", name_zh)
                continue
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "name": name_zh,
                        "name_en": name_en,
                        "osm_id": item["osm_id"],
                    },
                    "geometry": item["geojson"],
                }
            )
        (out / "districts.geojson").write_text(
            json.dumps(
                {"type": "FeatureCollection", "features": features},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(
            "districts written:",
            [
                f["properties"]["name_en"] or f["properties"]["name"]
                for f in features
            ],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
