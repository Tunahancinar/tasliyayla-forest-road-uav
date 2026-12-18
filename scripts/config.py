"""Paths used by all scripts.

Every path can be overridden with an environment variable, for example
    export TASLIYAYLA_DATA=/path/to/clipped_5cm
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Clipped and resampled 5 cm DEMs and orthophotos (output of 00_clip_resample.py)
DATA_DIR = Path(os.environ.get("TASLIYAYLA_DATA", ROOT / "data" / "clipped_5cm"))
# Ground control points (TUREF/TM33, EPSG:5255)
GCP_PROFILE = Path(os.environ.get("TASLIYAYLA_GCP_PROFILE", ROOT / "data" / "gcp" / "tasli_sev_orijinal_-5_12ykn_TM33.txt"))
GCP_GNSS = Path(os.environ.get("TASLIYAYLA_GCP_GNSS", ROOT / "data" / "gcp" / "seben20210612.txt"))
# Intermediate layers (10 cm grids, road axis, co-registration parameters)
WORK_DIR = Path(os.environ.get("TASLIYAYLA_WORK", ROOT / "work"))
# Tables, rasters and figures
OUT_DIR = Path(os.environ.get("TASLIYAYLA_OUT", ROOT / "output"))
FIG_DIR = OUT_DIR / "figures"

for p in (WORK_DIR, OUT_DIR, FIG_DIR):
    p.mkdir(parents=True, exist_ok=True)

# Survey tags as used in the file names of the clipped rasters.
# Note: the first survey was flown on 12 May 2020; the original products keep the tag 20200520.
TAGS = ["20200520", "20200913", "20201122", "20210612_RTK", "20230611_RTK"]
SURVEY_DATES = {"20200520": "2020-05-12", "20200913": "2020-09-13", "20201122": "2020-11-22",
                "20210612_RTK": "2021-06-12", "20230611_RTK": "2023-06-11"}
REFERENCE = "20210612_RTK"
