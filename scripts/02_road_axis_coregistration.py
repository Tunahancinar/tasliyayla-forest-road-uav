# -*- coding: utf-8 -*-
"""Yalnız RTK verisiyle: yol maskesi, kıvrımlı eksen (S, NC) ve hizalama senaryoları (referans 2021-06-12 RTK)."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import sys, json, pickle
import numpy as np, cv2, rasterio
import coreg; coreg.R = 0.1
from coreg import corridor_coreg, shift, axis_coords, sn_grid, nmad
from common import TAGS, read_orto, dem_path

R = 0.1
d = dict(np.load(WORK_S + 'd10.npz'))
# 1) yol maskesi: 5 RTK tarihinde parlak, düşük ExG, alçak yüzey; en az 3 tarihte oy
masks = []
for t in TAGS:
    o = read_orto(t, 2).astype('float32'); r, g, b, a = o
    gray = (r+g+b)/3; exg = d[f'{t}_exg']; v = a > 200
    thr = np.percentile(gray[v], 88)
    road = v & (gray > thr) & (exg < 0.06) & (d[f'{t}_ndsm'] < 0.3)
    road = cv2.morphologyEx(road.astype('uint8'), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(road)
    masks.append(lab == 1+np.argmax(st[1:, cv2.CC_STAT_AREA]))
road = np.sum(masks, 0) >= 3
np.save(WORK_S + 'road.npy', road)
# 2) eksen: PCA + kıvrımlı eksen (yol pikselleri n medyanına 4. derece polinom)
mu, e1, e2 = axis_coords(road); np.savez(WORK_S + 'axis.npz', mu=mu, e1=e1, e2=e2)
S, N = sn_grid(road.shape, mu, e1, e2)
rs, rn = S[road], N[road]; bins = np.arange(rs.min()-1, rs.max()+5, 5); bc = []; bn = []
for a_, b_ in zip(bins[:-1], bins[1:]):
    m = (rs >= a_) & (rs < b_)
    if m.sum() > 50: bc.append((a_+b_)/2); bn.append(np.median(rn[m]))
bc, bn = np.array(bc), np.array(bn); p = np.polyfit(bc, bn, 4)
NC = (N - np.polyval(p, np.clip(S, bc.min(), bc.max()))).astype('float32')
np.save(WORK_S + 'NC.npy', NC); np.save(WORK_S + 'S.npy', S.astype('float32'))
# döndürülmüş görüntü ızgarası (yardımcı)
sg = np.arange(-110, 150, 0.2); ng = np.arange(-25, 25, 0.2); SS, NN = np.meshgrid(sg, ng)
X = mu[0]+SS*e1[0]+NN*e2[0]; Y = mu[1]+SS*e1[1]+NN*e2[1]
np.savez(WORK_S + 'rotgrid.npz', cols=(X/R).astype('float32'), rows=(-Y/R).astype('float32'), sg=sg, ng=ng)
print('yol alanı %.0f m2, eksen sapması %.1f..%.1f m' % (road.sum()*R*R, bn.min(), bn.max()))

# 3) hizalama senaryoları, referans RTK 2021
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
G = {t: d[f'{t}_valid'] & ~cv2.dilate((d[f'{t}_ndsm'] > 0.7).astype('uint8'), k).astype(bool) for t in TAGS}
band = (np.abs(NC) >= 7) & (np.abs(NC) < 25) & (S > -100) & (S < 125)
REF = '20210612_RTK'; ref = d[f'{REF}_z']
with rasterio.open(dem_path(TAGS[0])) as s_: tr10 = s_.transform*rasterio.Affine.scale(2)
from common import load_gcps
P = load_gcps()
RC = [(int(rr), int(cc)) for cc, rr in [~tr10*(E, Nn) for _, _, E, Nn, _ in P]]; Zp = np.array([p_[4] for p_ in P])
Sp = np.array([S[a, b] for a, b in RC])
def perr(z): return np.array([np.nanmedian(z[a-1:a+2, b-1:b+2]) for a, b in RC]) - Zp
par = {'ham': {}, 'bant': {}, 'karma': {}}
for t in TAGS:
    par['ham'][t] = dict(dx=0, dy=0, a=0, b=0, c=0)
    A = np.stack([np.ones_like(Sp), Sp/100], 1)
    if t == REF:
        (a2, b2), *_ = np.linalg.lstsq(A, perr(ref), rcond=None)
        par['bant'][t] = dict(dx=0, dy=0, a=0, b=0, c=0); par['karma'][t] = dict(dx=0, dy=0, a=a2, b=b2, c=0); continue
    st = G[REF] & G[t] & band
    zc, info = corridor_coreg(ref, d[f'{t}_z'], st, np.ones_like(st), S, NC, 'plane')
    a, b, c = info['coef']; par['bant'][t] = dict(dx=info['dx'], dy=info['dy'], a=a, b=b, c=c)
    zt = shift(d[f'{t}_z'], info['dx'], info['dy']) - c*NC/100
    (a2, b2), *_ = np.linalg.lstsq(A, perr(zt), rcond=None)
    par['karma'][t] = dict(dx=info['dx'], dy=info['dy'], a=a2, b=b2, c=c)
    print(f"{t:14s} bant: dx {info['dx']:+.3f} dy {info['dy']:+.3f} a {a:+.3f} b {b*10:+.2f} mm/m c {c*10:+.1f} mm/m | bant NMAD {nmad((zc-ref)[st]):.3f}")
json.dump(par, open(WORK_S + 'coreg_senaryo.json', 'w'), indent=1, default=float)
