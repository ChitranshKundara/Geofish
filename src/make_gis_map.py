"""Draw the Folium GIS map of Jharkhand water bodies.

Site coordinates are illustrative (Ranchi, Dhanbad, Jamshedpur, Bokaro,
Hazaribagh, Deoghar) with estimated densities from the counting results.
Replace coordinates and densities with field values when available.

Usage
-----
python src/make_gis_map.py
"""

from __future__ import annotations

from pathlib import Path

import folium

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

SITES = [
    ("Ranchi Pond", 23.3441, 85.3096, 0.062),
    ("Dhanbad Reservoir", 23.7957, 86.4304, 0.048),
    ("Jamshedpur Lake", 22.8046, 86.2029, 0.071),
    ("Bokaro Pond", 23.6693, 86.1511, 0.035),
    ("Hazaribagh Wetland", 23.9981, 85.3617, 0.054),
    ("Deoghar Pond", 24.4826, 86.6960, 0.041),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = folium.Map(location=[23.9, 85.9], zoom_start=7, tiles="OpenStreetMap")
    for name, lat, lon, dens in SITES:
        folium.CircleMarker(
            [lat, lon], radius=6 + dens * 200,
            popup=f"{name}<br>est. density {dens} fish/m²",
            tooltip=name, color="blue", fill=True, fill_opacity=0.6,
        ).add_to(m)
    dst = OUT / "jharkhand_map.html"
    m.save(dst)
    print("saved:", dst)


if __name__ == "__main__":
    main()
