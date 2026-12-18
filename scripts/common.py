"""Shared readers for the clipped rasters and the ground control points."""
import numpy as np
import rasterio
from config import DATA_DIR, GCP_PROFILE, GCP_GNSS, TAGS  # noqa: F401


def dem_path(t):
    return str(DATA_DIR / f"{t}_DEM_5cm.tif")


def orto_path(t):
    return str(DATA_DIR / f"{t}_ORTO_5cm.tif")


def read_dem(t, step=1):
    """Read a DEM at 5 cm (step=1) or block-averaged (step=2 gives 10 cm)."""
    with rasterio.open(dem_path(t)) as s:
        if step == 1:
            a = s.read(1)
        else:
            a = s.read(1, out_shape=(s.height // step, s.width // step),
                       resampling=rasterio.enums.Resampling.average)
        a = a.astype("float32"); a[a < -1000] = np.nan
        return a, s.transform, s.crs


def read_orto(t, step=1):
    with rasterio.open(orto_path(t)) as s:
        if step == 1:
            return s.read()
        return s.read(out_shape=(4, s.height // step, s.width // step),
                      resampling=rasterio.enums.Resampling.average)


def hillshade(z, res, az=315, alt=45):
    gy, gx = np.gradient(z, res)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    a = np.radians(az); e = np.radians(alt)
    return np.sin(e) * np.cos(slope) + np.cos(e) * np.sin(slope) * np.cos(a - aspect)


def load_gcps():
    """Return the 15 GCPs as (type, id, easting, northing, elevation)."""
    pts = np.loadtxt(GCP_PROFILE)
    seb = np.loadtxt(GCP_GNSS, delimiter=",")
    return ([("Profile", int(p[0]), p[1], p[2], p[3]) for p in pts]
            + [("GNSS", int(p[0]), p[2], p[1], p[3]) for p in seb])
