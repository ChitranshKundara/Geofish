"""Download the BrackishMOT detection/tracking dataset from Kaggle."""

import os
from pathlib import Path

import kagglehub

DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "detection"


def main() -> None:
    os.environ.setdefault("KAGGLE_API_TOKEN", Path.home().joinpath(".kaggle", "access_token").read_text().strip())
    path = kagglehub.dataset_download("maltepedersen/brackishmot")
    print("downloaded to:", path)
    if not DEST.exists():
        DEST.symlink_to(path, target_is_directory=True) if os.name != "nt" else None
    print("done")


if __name__ == "__main__":
    main()
