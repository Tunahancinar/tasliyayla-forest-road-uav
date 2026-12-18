# -*- coding: utf-8 -*-
"""Yol platformu deformasyon analizi, 3 hizalama senaryosu (ham / bant / karma), 5 cm."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import sys, json, pickle, os
import numpy as np, cv2, rasterio
from datetime import date
from common import TAGS, dem_path, read_dem
from coreg import shift, nmad

R = 0.05; OUT = OUT_S; os.makedirs(OUT, exist_ok=True)
NMIN, NMAX = -3.0, 2.5; SMIN, SMAX = -90.0, 110.0
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
PAIRS = list(zip(SEQ[:-1], SEQ[1:])) + [(SEQ[0], SEQ[-1])]
from config import SURVEY_DATES
def day(t): return date.fromisoformat(SURVEY_DATES.get(t, f'{t[:4]}-{t[4:6]}-{t[6:8]}'))

d10 = dict(np.load(WORK_S + 'd10.npz'))
NC10 = np.load(WORK_S + 'NC.npy'); S10 = np.load(WORK_S + 'S.npy')
with rasterio.open(dem_path(TAGS[0])) as s: H, W, tr, crs = s.height, s.width, s.transform, s.crs
def up(a, it=cv2.INTER_LINEAR): return cv2.resize(a.astype('float32'), (W, H), interpolation=it)
NCf = up(NC10); Sf = up(S10)
win = (np.abs(NCf) < 26) & (Sf > SMIN-5) & (Sf < SMAX+5)
rr, cc = np.nonzero(win); r0, r1, c0, c1 = rr.min(), rr.max()+1, cc.min(), cc.max()+1
NC = NCf[r0:r1, c0:c1]; S = Sf[r0:r1, c0:c1]; del NCf, Sf, win
trw = tr*rasterio.Affine.translation(c0, r0)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
VAL = {}; GR = {}; ZR = {}
for t in TAGS:
    z, _, _ = read_dem(t); ZR[t] = z[r0:r1, c0:c1].copy(); del z
    v = up(d10[f'{t}_valid'].astype('float32'), cv2.INTER_NEAREST)[r0:r1, c0:c1] > 0.5
    tree = cv2.dilate((d10[f'{t}_ndsm'] > 0.7).astype('uint8'), k)
    tree = up(tree, cv2.INTER_NEAREST)[r0:r1, c0:c1] > 0.5
    nds = up(d10[f'{t}_ndsm'])[r0:r1, c0:c1]
    VAL[t] = v & np.isfinite(ZR[t]); GR[t] = VAL[t] & ~tree & (nds < 0.4)
plat = (NC >= NMIN) & (NC <= NMAX) & (S > SMIN) & (S < SMAX)
band = (np.abs(NC) >= 7) & (np.abs(NC) < 25) & (S > SMIN) & (S < SMAX)
par = json.load(open(WORK_S + 'coreg_senaryo.json'))

from common import load_gcps
pts = load_gcps()
RCp = [(int(b_), int(a_)) for a_, b_ in [~trw*(E, N) for _, _, E, N, _ in pts]]
Zp = np.array([p[4] for p in pts])

def corrected(t, p):
    z = ZR[t]
    if p['dx'] or p['dy']:
        z = shift(z, p['dx'], p['dy'])  # coreg.shift R=0.1 varsayar -> aşağıda düzeltilir
    return (z - (p['a'] + p['b']*S/100 + p['c']*NC/100)).astype('float32')

import coreg; coreg.R = R   # 5 cm grid için kaydırma piksel ölçeği

def run(scn):
    P = par[scn]; Z = {t: corrected(t, P[t]) for t in TAGS}
    M = {t: plat & GR[t] & np.isfinite(Z[t]) for t in TAGS}
    res = dict(senaryo=scn)
    # doğruluk: noktalar
    acc = []
    for t in TAGS:
        e = np.array([np.nanmedian(Z[t][a-2:a+3, b-2:b+3]) for a, b in RCp]) - Zp
        acc.append(dict(veri=t, ortalama=e.mean(), std=e.std(ddof=1), rmse=np.sqrt((e**2).mean()),
                        min=e.min(), max=e.max(), hatalar=e))
    res['acc'] = acc
    # DoD ve LoD
    rows = []; DOD = {}
    sb = np.arange(SMIN, SMAX+0.1, 10.0)
    for a, b in PAIRS:
        dh = Z[b]-Z[a]
        # stabil bant: rastgele (piksel) ve sistematik (10 m segment) hata
        stb = band & GR[a] & GR[b] & np.isfinite(dh); rb = dh[stb]
        sig_pix = float(nmad(rb)); bias_band = float(np.median(rb))
        segm = []
        for s0, s1 in zip(sb[:-1], sb[1:]):
            q = stb & (S >= s0) & (S < s1)
            if q.sum()*R*R > 20: segm.append(np.median(dh[q]))
        sig_seg = float(np.sqrt(np.mean(np.square(segm)))) if segm else np.nan
        lod = 1.96*sig_pix
        m = M[a] & M[b]; v = dh[m]; dhm = np.where(m, dh, np.nan); DOD[(a, b)] = dhm
        ero = v < -lod; dep = v > lod; days = (day(b)-day(a)).days
        rows.append(dict(donem=f'{a[:8]}→{b[:8]}', a=a, b=b, gun=days, alan_m2=m.sum()*R*R,
                         sigma_piksel=sig_pix, lod95=lod, sigma_segment=sig_seg, bant_medyan=bias_band,
                         ort_dh=float(v.mean()), medyan_dh=float(np.median(v)), nmad_dh=float(nmad(v)),
                         p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                         ort_anlamli='evet' if abs(v.mean()) > 1.96*sig_seg else 'hayır',
                         asinim_alan_m2=ero.sum()*R*R, birikim_alan_m2=dep.sum()*R*R,
                         asinim_hacim_m3=float(-v[ero].sum()*R*R), birikim_hacim_m3=float(v[dep].sum()*R*R),
                         net_hacim_m3=float(v[ero | dep].sum()*R*R), net_hacim_esiksiz_m3=float(v.sum()*R*R),
                         hacim_belirsizlik_m3=float(1.96*sig_seg*m.sum()*R*R),
                         anlamli_oran=float((ero | dep).mean()), ort_hiz_mm_yil=float(v.mean()*1000*365.25/days)))
    res['dod'] = rows
    # segment
    seg = []
    for s0, s1 in zip(sb[:-1], sb[1:]):
        row = dict(segment=f'{s0:+.0f}..{s1:+.0f}', s_orta=(s0+s1)/2)
        for (a, b), rw in zip(PAIRS, rows):
            dh = DOD[(a, b)]; q = (S >= s0) & (S < s1) & np.isfinite(dh); key = f'{a[:8]}→{b[:8]}'
            if q.sum()*R*R < 10: row[key] = np.nan; row[key+' anlamlı'] = ''; continue
            mu = float(np.mean(dh[q])); row[key] = mu
            row[key+' anlamlı'] = 'evet' if abs(mu) > 1.96*rw['sigma_segment'] else 'hayır'
        seg.append(row)
    res['seg'] = seg
    # boyuna profil (1 m)
    pb = np.arange(SMIN, SMAX+0.1, 1.0); pc = (pb[:-1]+pb[1:])/2; prof = {}
    for t in SEQ:
        m = M[t]; idx = np.digitize(S[m], pb)-1; zz = Z[t][m]; o = np.full(pc.size, np.nan)
        for i in range(pc.size):
            q = idx == i
            if q.sum() > 200: o[i] = np.median(zz[q])
        prof[t] = o
    res['sc'] = pc; res['prof'] = prof
    # yüzey: pürüzlülük, tekerlek izi, enine eğim (10 m)
    rough = []
    for s0, s1 in zip(sb[:-1], sb[1:]):
        row = dict(segment=f'{s0:+.0f}..{s1:+.0f}', s_orta=(s0+s1)/2)
        for t in SEQ:
            q = M[t] & (S >= s0) & (S < s1) & (NC >= -2.0) & (NC <= 1.5)
            if q.sum()*R*R < 8:
                for kk in ('pürüzlülük_mm', 'iz_derinliği_mm', 'enine_eğim_%'): row[f'{t} {kk}'] = np.nan
                continue
            ss, nn, zz = S[q], NC[q], Z[t][q]
            A = np.stack([np.ones_like(ss), ss-ss.mean(), nn-nn.mean(), (ss-ss.mean())**2], 1)
            c, *_ = np.linalg.lstsq(A, zz, rcond=None); rs = zz-A@c
            row[f'{t} pürüzlülük_mm'] = float(nmad(rs)*1000)
            row[f'{t} iz_derinliği_mm'] = float((np.percentile(rs, 95)-np.percentile(rs, 5))*1000)
            row[f'{t} enine_eğim_%'] = float(c[2]*100)
        rough.append(row)
    res['rough'] = rough
    # enkesitler
    xs = {}
    for s0 in (-70, -30, 10, 50, 90):
        sel0 = (S >= s0-1) & (S < s0+1) & (NC > -10) & (NC < 12)
        nb = np.arange(-10, 12.01, 0.1); ncs = (nb[:-1]+nb[1:])/2; xs[s0] = {'n': ncs}
        for t in SEQ:
            q = sel0 & GR[t] & np.isfinite(Z[t]); idx = np.digitize(NC[q], nb)-1; zz = Z[t][q]; o = np.full(ncs.size, np.nan)
            for i in range(ncs.size):
                w = idx == i
                if w.sum() > 5: o[i] = np.median(zz[w])
            xs[s0][t] = o
    res['xs'] = xs
    return res, DOD, Z

ALL = {}
for scn in ('ham', 'bant', 'karma'):
    res, DOD, Z = run(scn); ALL[scn] = res
    print(f'\n=== {scn} ===')
    for a in res['acc']: print(f"  {a['veri']:14s} nokta ort {a['ortalama']:+.3f} RMSE {a['rmse']:.3f}")
    for r_ in res['dod']:
        print(f"  {r_['donem']:20s} gün {r_['gun']:4d} | σpix {r_['sigma_piksel']:.3f} LoD {r_['lod95']:.3f} σseg {r_['sigma_segment']:.3f} | ort dh {r_['ort_dh']:+.3f} ({r_['ort_anlamli']}) p5/p95 {r_['p05']:+.2f}/{r_['p95']:+.2f} | aşınım {r_['asinim_hacim_m3']:.1f} birikim {r_['birikim_hacim_m3']:.1f} net {r_['net_hacim_m3']:+.1f} m3 (eşiksiz {r_['net_hacim_esiksiz_m3']:+.1f} ± {r_['hacim_belirsizlik_m3']:.1f})")
    if scn == 'bant':
        # ana senaryonun DoD GeoTIFF'leri ve şerit dizileri
        pr = dict(driver='GTiff', width=c1-c0, height=r1-r0, count=2, dtype='float32', crs=crs, transform=trw,
                  nodata=-9999, compress='DEFLATE', predictor=3, tiled=True)
        for (a, b), rw in zip(DOD.keys(), res['dod']):
            dh = DOD[(a, b)]; lod = rw['lod95']
            cls = np.where(np.isfinite(dh), np.where(dh < -lod, -1, np.where(dh > lod, 1, 0)), -9999).astype('float32')
            with rasterio.open(OUT+f'DoD_{a[:8]}_{b[:8]}_yol_bant.tif', 'w', **pr) as dst:
                dst.write(np.nan_to_num(dh, nan=-9999).astype('float32'), 1); dst.write(cls, 2)
                dst.set_band_description(1, 'dh_m'); dst.set_band_description(2, 'LoD95: -1 asinim, 0 anlamsiz, 1 birikim')
        np.savez_compressed(OUT+'serit_bant.npz', S=S, NC=NC, **{f'dod_{a[:8]}_{b[:8]}': DOD[(a, b)] for a, b in PAIRS},
                            hs=Z['20210612_RTK'])
pickle.dump(dict(ALL=ALL, P=pts, NMIN=NMIN, NMAX=NMAX, par=par), open(OUT+'sonuclar2.pkl', 'wb'))
