"""Step 1. Build the 10 cm working layers of every survey.

For each survey the DEM is block-averaged to 10 cm and the following layers are stored
in work/d10.npz:
  z     elevation (m)
  valid finite elevation and an opaque orthophoto pixel
  ndsm  normalised surface model, z minus its morphological opening with a 6 m disc (Eq. 1)
  veg   ndsm > 0.7 m with a 0.5 m buffer (trees and shrubs)
  exg   excess green index of the orthophoto, 2g - r - b (Eq. 2)
"""
import numpy as np
import cv2
from config import WORK_DIR, TAGS
from common import read_dem, read_orto

DISC = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))   # 6 m diameter at 10 cm
BUF = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))    # 0.5 m buffer

out = {}
for t in TAGS:
    z, tr, _ = read_dem(t, 2)
    o = read_orto(t, 2).astype("float32")
    valid = np.isfinite(z) & (o[3] > 200)
    zf = z.copy(); zf[~np.isfinite(zf)] = np.nanmin(z)
    ndsm = np.clip(zf - cv2.morphologyEx(zf, cv2.MORPH_OPEN, DISC), 0, None)
    ndsm[~np.isfinite(z)] = 0
    veg = cv2.dilate((ndsm > 0.7).astype("uint8"), BUF).astype(bool)
    r, g, b = o[0], o[1], o[2]
    s = r + g + b
    with np.errstate(invalid="ignore", divide="ignore"):
        exg = np.nan_to_num((2 * g - r - b) / s).astype("float32")
    out.update({f"{t}_z": z, f"{t}_valid": valid, f"{t}_ndsm": ndsm.astype("float32"),
                f"{t}_veg": veg, f"{t}_exg": exg})
    print(t, "valid pixels:", int(valid.sum()))
out["tr"] = np.array(tr)[:6]
np.savez(WORK_DIR / "d10.npz", **out)
print("saved", WORK_DIR / "d10.npz")
