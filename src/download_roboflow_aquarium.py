"""Download the Aquarium Combined dataset versions from Roboflow in YOLOv8 format.

v6 = clean 638 images; v3 = 4,670 images with server-side blur/brightness
augmentation already applied by Roboflow.
"""

import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY_FILE = Path.home() / ".kaggle" / "access_token"  # placeholder, real key below
KEY = "mAtR96O0OpxwTwPfOQIa"
OUT = ROOT / "data" / "raw" / "detection" / "roboflow"
OUT.mkdir(parents=True, exist_ok=True)


def export_zip(version: int, name: str) -> None:
    url = f"https://api.roboflow.com/brad-dwyer/aquarium-combined/{version}/yolov8?api_key={KEY}"
    meta = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read())
    link = meta["export"]["link"]
    dest = OUT / f"{name}.zip"
    subprocess.run(["curl.exe", "-sS", "-L", "--retry", "5", "-o", str(dest), link], check=True)
    print(f"{name}: {dest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    export_zip(6, "aquarium_v6_clean")
    export_zip(3, "aquarium_v3_augmented")
