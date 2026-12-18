# -*- coding: utf-8 -*-
"""Yol kenarları ve genişlik: 1 m istasyonlarda enkesit eğim kırığı (bant hizalı DEM, 10 cm)."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import sys, json, pickle
import numpy as np, cv2
import coreg; coreg.R = 0.1
from coreg import shift
OUT = OUT_S
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
d = dict(np.load(WORK_S + 'd10.npz')); NC = np.load(WORK_S + 'NC.npy'); S = np.load(WORK_S + 'S.npy')
par = json.load(open(WORK_S + 'coreg_senaryo.json'))['bant']
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
cor = (NC > -9) & (NC < 11) & (S > -90) & (S < 110)
rr, cc = np.nonzero(cor); r0, r1, c0, c1 = rr.min(), rr.max()+1, cc.min(), cc.max()+1
Sc, Nc, cr = S[r0:r1, c0:c1], NC[r0:r1, c0:c1], cor[r0:r1, c0:c1]
SB = np.arange(-90, 110.01, 1.0); NB = np.arange(-9, 11.001, 0.1); ncen = (NB[:-1]+NB[1:])/2
TH = np.tan(np.radians(18))      # platform / şev ayrımı için eğim eşiği
def edges(prof):
    """prof: n'e göre kot. Merkezden dışa doğru ilk 0.3 m boyunca eşik üstü eğimi bul."""
    ok = np.isfinite(prof)
    if ok.sum() < 0.6*prof.size: return np.nan, np.nan
    p = np.interp(ncen, ncen[ok], prof[ok]); p = np.convolve(p, np.ones(3)/3, 'same')
    g = np.abs(np.gradient(p, 0.1)); steep = g > TH
    c = np.argmin(np.abs(ncen-0.5))
    if steep[c]: return np.nan, np.nan
    run = np.convolve(steep.astype(int), np.ones(3, int), 'same') >= 3
    right = np.nan; left = np.nan
    for i in range(c, len(ncen)-1):
        if run[i]: right = ncen[i]; break
    for i in range(c, 0, -1):
        if run[i]: left = ncen[i]; break
    return left, right
res = {}
for t in SEQ:
    p = par[t]; z = d[f'{t}_z']
    if p['dx'] or p['dy']: z = shift(z, p['dx'], p['dy'])
    z = (z - (p['a'] + p['b']*S/100 + p['c']*NC/100))[r0:r1, c0:c1]
    tree = cv2.dilate((d[f'{t}_ndsm'] > 0.7).astype('uint8'), k).astype(bool)[r0:r1, c0:c1]
    m = cr & np.isfinite(z) & ~tree
    si = np.digitize(Sc[m], SB)-1; ni = np.digitize(Nc[m], NB)-1; zz = z[m]
    # istasyon x n bölmesi medyanı
    key = si*len(ncen)+ni; o = np.argsort(key); key, zz = key[o], zz[o]
    u, st = np.unique(key, return_index=True); en = np.r_[st[1:], key.size]
    G = np.full((len(SB)-1)*len(ncen), np.nan)
    for kk, a, b in zip(u, st, en):
        if b-a >= 3: G[kk] = np.median(zz[a:b])
    G = G.reshape(len(SB)-1, len(ncen))
    L = np.full(len(SB)-1, np.nan); Rg = L.copy(); Zc = L.copy()
    for i in range(len(SB)-1):
        L[i], Rg[i] = edges(G[i])
    res[t] = dict(sol=L, sag=Rg, gen=Rg-L, G=G)
    print(t, 'geçerli istasyon', np.isfinite(Rg-L).sum(), 'medyan genişlik %.2f m' % np.nanmedian(Rg-L),
          'sol (dolgu kreti) %.2f, sağ (kazı topuğu) %.2f' % (np.nanmedian(L), np.nanmedian(Rg)))
res['s'] = (SB[:-1]+SB[1:])/2; res['ncen'] = ncen
pickle.dump(res, open(OUT+'kenar.pkl', 'wb'))
