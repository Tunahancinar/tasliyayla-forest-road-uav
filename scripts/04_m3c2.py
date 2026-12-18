# -*- coding: utf-8 -*-
"""M3C2 (Lague vd. 2013) yol koridoru, bant hizalı DEM'lerden nokta bulutları (10 cm)."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import sys, json, pickle
import numpy as np, cv2, rasterio, py4dgeo
import coreg; coreg.R = 0.1
from coreg import shift, nmad
from common import TAGS, dem_path

OUT = OUT_S
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
PAIRS = list(zip(SEQ[:-1], SEQ[1:])) + [(SEQ[0], SEQ[-1])]
d = dict(np.load(WORK_S + 'd10.npz')); NC = np.load(WORK_S + 'NC.npy'); S = np.load(WORK_S + 'S.npy')
par = json.load(open(WORK_S + 'coreg_senaryo.json'))['bant']
res2 = pickle.load(open(OUT+'sonuclar2.pkl', 'rb'))['ALL']['bant']['dod']
with rasterio.open(dem_path(TAGS[0])) as s: tr10 = s.transform*rasterio.Affine.scale(2)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
cor = (np.abs(NC) < 15) & (S > -90) & (S < 110)
rr, cc = np.nonzero(cor); r0, r1, c0, c1 = rr.min(), rr.max()+1, cc.min(), cc.max()+1
cor = cor[r0:r1, c0:c1]; Sc = S[r0:r1, c0:c1]; Nc = NC[r0:r1, c0:c1]
yy, xx = np.mgrid[r0:r1, c0:c1]
X = tr10.c + (xx+0.5)*tr10.a; Y = tr10.f + (yy+0.5)*tr10.e
X0, Y0 = X.mean(), Y.mean()       # sayısal kararlılık için yerel orijin

def epoch(t):
    p = par[t]; z = d[f'{t}_z']
    if p['dx'] or p['dy']: z = shift(z, p['dx'], p['dy'])
    z = z - (p['a'] + p['b']*S/100 + p['c']*NC/100)
    z = z[r0:r1, c0:c1]
    tree = cv2.dilate((d[f'{t}_ndsm'] > 0.7).astype('uint8'), k).astype(bool)[r0:r1, c0:c1]
    v = d[f'{t}_valid'][r0:r1, c0:c1]
    m = cor & v & ~tree & np.isfinite(z)
    return np.column_stack([X[m]-X0, Y[m]-Y0, z[m]]).astype('float64'), z

EP = {}; ZC = {}
for t in SEQ:
    xyz, z = epoch(t); EP[t] = py4dgeo.Epoch(xyz); ZC[t] = z
    print(t, xyz.shape[0], 'nokta')

# çekirdek noktalar: 0.5 m grid, referans 2021 RTK yüzeyi üzerinde
step = 5
cm = np.zeros_like(cor); cm[::step, ::step] = True
zr = ZC['20210612_RTK']; cm &= cor & np.isfinite(zr)
core = np.column_stack([X[cm]-X0, Y[cm]-Y0, zr[cm]])
cS, cN = Sc[cm], Nc[cm]
print('çekirdek nokta', core.shape[0])

out = dict(core_xy=np.column_stack([X[cm], Y[cm]]), S=cS, N=cN, z=zr[cm])
summ = []
for (a, b), rw in zip(PAIRS, res2):
    reg = rw['sigma_segment']
    alg = py4dgeo.M3C2(epochs=(EP[a], EP[b]), corepoints=core, cyl_radius=0.5,
                       normal_radii=(0.5, 1.0, 1.5), max_distance=3.0, registration_error=reg)
    dist, unc = alg.run()
    lod = unc['lodetection']
    key = f'{a[:8]}_{b[:8]}'
    out[f'dist_{key}'] = dist; out[f'lod_{key}'] = lod
    out[f'spread1_{key}'] = unc['spread1']; out[f'num1_{key}'] = unc['num_samples1']
    ok = np.isfinite(dist)
    sig = ok & (np.abs(dist) > lod)
    # bölgeler: platform, kazı tarafı (n>3.5), dolgu tarafı (n<-2.5)
    zones = {'platform': (cN >= -3.0) & (cN <= 2.5), 'kazi_tarafi': cN > 2.5, 'dolgu_tarafi': cN < -3.0}
    row = dict(donem=f'{a[:8]}→{b[:8]}', reg_hata=reg, cekirdek=int(ok.sum()), lod_medyan=float(np.nanmedian(lod[ok])),
               anlamli_oran=float(sig.sum()/ok.sum()))
    for zn, zm in zones.items():
        q = ok & zm; qs = q & sig
        row[f'{zn}_medyan_m'] = float(np.median(dist[q])); row[f'{zn}_nmad_m'] = float(nmad(dist[q]))
        row[f'{zn}_anlamli_oran'] = float(qs.sum()/q.sum())
        row[f'{zn}_anlamli_pozitif_oran'] = float((qs & (dist > 0)).sum()/q.sum())
        row[f'{zn}_anlamli_negatif_oran'] = float((qs & (dist < 0)).sum()/q.sum())
    summ.append(row)
    print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items()})
# M3C2 ile DoD karşılaştırması (platformda dikey ~ normal)
pickle.dump(dict(out=out, summ=summ, X0=X0, Y0=Y0), open(OUT+'m3c2.pkl', 'wb'))
