# -*- coding: utf-8 -*-
"""Ek analizler: (1) variogram tabanlı belirsizlik, (2) kazı/dolgu şevi analizi, (3) 2023 tanı testleri. Yalnız RTK, bant senaryosu."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import sys, json, pickle
import numpy as np, cv2
from scipy.optimize import curve_fit
import coreg; coreg.R = 0.1
from coreg import shift, nmad, corridor_coreg, slope_aspect
from common import TAGS
OUT = OUT_S; R = 0.1; A = R*R
d = dict(np.load(WORK_S + 'd10.npz')); NC = np.load(WORK_S + 'NC.npy'); S = np.load(WORK_S + 'S.npy')
par = json.load(open(WORK_S + 'coreg_senaryo.json'))['bant']
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
PAIRS = list(zip(SEQ[:-1], SEQ[1:])) + [(SEQ[0], SEQ[-1])]
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
G = {t: d[f'{t}_valid'] & ~cv2.dilate((d[f'{t}_ndsm'] > 0.7).astype('uint8'), k).astype(bool) for t in TAGS}
def Z(t):
    p = par[t]; z = d[f'{t}_z']
    if p['dx'] or p['dy']: z = shift(z, p['dx'], p['dy'])
    return (z - (p['a'] + p['b']*S/100 + p['c']*NC/100)).astype('float32')
ZZ = {t: Z(t) for t in TAGS}
band = (np.abs(NC) >= 7) & (np.abs(NC) < 25) & (S > -90) & (S < 110)
plat = (NC >= -3.0) & (NC <= 2.5) & (S > -90) & (S < 102)
rng = np.random.default_rng(42)
yy, xx = np.mgrid[0:NC.shape[0], 0:NC.shape[1]]

def sph(h, c0, c1, a1, c2, a2):   # nugget + iki küresel model
    def s(h, c, a): return np.where(h < a, c*(1.5*h/a - 0.5*(h/a)**3), c)
    return c0 + s(h, c1, a1) + s(h, c2, a2)

# ---------- 1) variogram ----------
VG = {}; unc = []
for a, b in PAIRS:
    dh = ZZ[b]-ZZ[a]; st = band & G[a] & G[b] & np.isfinite(dh)
    iy, ix = np.nonzero(st); v = dh[st]; v = v - np.median(v)
    keep = np.abs(v) < 4*nmad(v); iy, ix, v = iy[keep], ix[keep], v[keep]
    n = 6000; sel = rng.choice(v.size, n, replace=False)
    P = np.column_stack([ix[sel]*R, iy[sel]*R]); vv = v[sel]
    i1 = rng.integers(0, n, 400000); i2 = rng.integers(0, n, 400000)
    h = np.hypot(*(P[i1]-P[i2]).T); g = 0.5*(vv[i1]-vv[i2])**2
    bins = np.r_[0.2, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 40, 60, 80]
    hc, gc, nc = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        q = (h >= lo) & (h < hi)
        if q.sum() > 200: hc.append(h[q].mean()); gc.append(np.mean(g[q])); nc.append(q.sum())
    hc, gc = np.array(hc), np.array(gc); s2 = np.var(vv)
    try:
        p, _ = curve_fit(sph, hc, gc, p0=[s2*0.3, s2*0.4, 3, s2*0.3, 30], bounds=([0, 0, 0.3, 0, 5], [s2*3, s2*3, 20, s2*3, 200]), maxfev=20000)
    except Exception:
        p = [s2*0.5, s2*0.5, 2, 0, 10]
    VG[(a, b)] = dict(h=hc, g=gc, p=p, n=np.array(nc))
    # platform ortalamasının belirsizliği: sayısal kovaryans ortalaması
    mp = plat & G[a] & G[b] & np.isfinite(dh); py, px = np.nonzero(mp)
    m = 3000; s_ = rng.choice(py.size, m, replace=False); Q = np.column_stack([px[s_]*R, py[s_]*R])
    j1 = rng.integers(0, m, 300000); j2 = rng.integers(0, m, 300000)
    hh = np.hypot(*(Q[j1]-Q[j2]).T); sill = p[0]+p[1]+p[3]
    C = sill - sph(hh, *p); C[hh == 0] = sill
    sig_mean = float(np.sqrt(max(np.mean(C), 0)))
    area = mp.sum()*A; meanv = float(np.mean(dh[mp]))
    unc.append(dict(donem=f'{a[:8]}→{b[:8]}', sill_m=float(np.sqrt(sill)), nugget_m=float(np.sqrt(p[0])), range1_m=float(p[2]), range2_m=float(p[4]),
                    platform_alan_m2=area, ort_dh_m=meanv, sigma_ort_m=sig_mean, net_hacim_m3=float(np.sum(dh[mp])*A),
                    sigma_hacim_m3=sig_mean*area, anlamli=('evet' if abs(meanv) > 1.96*sig_mean else 'hayır')))
    print(unc[-1])

# ---------- 2) şev analizi (geometri 2021 RTK referansından) ----------
E = pickle.load(open(OUT+'kenar.pkl', 'rb')); sE = E['s']
zr = ZZ['20210612_RTK']; slr, _ = slope_aspect(cv2.GaussianBlur(np.nan_to_num(zr, nan=np.nanmean(zr)), (0, 0), 2))
steep = slr > np.radians(18)
si = np.clip(np.round(S - sE[0]).astype(int), 0, sE.size-1)
toe = E['20210612_RTK']['sag'][si]; crest = E['20210612_RTK']['sol'][si]
cutz = (S > -90) & (S < 102) & np.isfinite(toe) & (NC >= toe) & (NC <= toe+8) & steep
fillz = (S > -90) & (S < 102) & np.isfinite(crest) & (NC <= crest) & (NC >= crest-8) & steep
# her bölgenin ana bileşenini koru (bitişik dik şerit)
def main_cc(m):
    n_, lab, st_, _ = cv2.connectedComponentsWithStats(m.astype('uint8'))
    keep = 1+np.argsort(st_[1:, cv2.CC_STAT_AREA])[::-1][:3]; return np.isin(lab, keep)
cutz, fillz = main_cc(cutz), main_cc(fillz)
slope_rows = []; seg_rows = []
for t in SEQ:
    sl, _ = slope_aspect(cv2.GaussianBlur(np.nan_to_num(ZZ[t], nan=np.nanmean(ZZ[t])), (0, 0), 2))
    for zn, zm in (('kazı şevi', cutz), ('dolgu şevi', fillz)):
        q = zm & G[t] & np.isfinite(ZZ[t])
        slope_rows.append(dict(tarih=t, sev=zn, alan_m2=q.sum()*A, egim_medyan_derece=float(np.degrees(np.median(sl[q]))),
                               egim_p90_derece=float(np.degrees(np.percentile(sl[q], 90)))))
    for s0 in range(-90, 100, 10):
        r_ = dict(tarih=t, s_orta=s0+5)
        for zn, zm in (('kazi', cutz), ('dolgu', fillz)):
            q = zm & G[t] & (S >= s0) & (S < s0+10)
            r_[f'{zn}_egim_derece'] = float(np.degrees(np.median(sl[q]))) if q.sum() > 300 else np.nan
            if t == '20210612_RTK':
                zz = zr[q]; r_[f'{zn}_yukseklik_m'] = float(np.percentile(zz, 98)-np.percentile(zz, 2)) if q.sum() > 300 else np.nan
        seg_rows.append(r_)
sev_vol = []
for a, b in PAIRS:
    dh = ZZ[b]-ZZ[a]; vg = VG[(a, b)]; p = vg['p']; sill = p[0]+p[1]+p[3]
    row = dict(donem=f'{a[:8]}→{b[:8]}')
    for zn, zm in (('kazı', cutz), ('dolgu', fillz), ('platform', plat)):
        q = zm & G[a] & G[b] & np.isfinite(dh); py, px = np.nonzero(q); area = q.sum()*A
        m = min(3000, py.size); s_ = rng.choice(py.size, m, replace=False); Q = np.column_stack([px[s_]*R, py[s_]*R])
        j1 = rng.integers(0, m, 200000); j2 = rng.integers(0, m, 200000); hh = np.hypot(*(Q[j1]-Q[j2]).T)
        C = sill - sph(hh, *p); C[hh == 0] = sill; sm = float(np.sqrt(max(np.mean(C), 0)))
        row.update({f'{zn}_alan_m2': area, f'{zn}_ort_dh_m': float(np.mean(dh[q])), f'{zn}_net_hacim_m3': float(dh[q].sum()*A),
                    f'{zn}_sigma_hacim_m3': sm*area})
    row['toplam_net_m3'] = row['kazı_net_hacim_m3']+row['dolgu_net_hacim_m3']+row['platform_net_hacim_m3']
    row['toplam_sigma_m3'] = float(np.sqrt(row['kazı_sigma_hacim_m3']**2+row['dolgu_sigma_hacim_m3']**2+row['platform_sigma_hacim_m3']**2))
    sev_vol.append(row); print({k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in row.items()})
for r_ in slope_rows: print(r_['tarih'], r_['sev'], round(r_['egim_medyan_derece'], 1), round(r_['egim_p90_derece'], 1), round(r_['alan_m2']))

# ---------- 3) 2023 tanı testleri: koridor-yerel hizalama büyüklüğü ----------
cor = (np.abs(NC) < 12) & (S > -90) & (S < 102); diag = []
ref = d['20210612_RTK_z']
for t in ['20200520', '20200913', '20201122', '20230611_RTK']:
    st = G['20210612_RTK'] & G[t] & cor
    zc, info = corridor_coreg(ref, d[f'{t}_z'], st, np.ones_like(st), S, NC, 'plane')
    dh = zc-ref; mp = plat & G[t] & G['20210612_RTK'] & np.isfinite(dh)
    seg = [np.median(dh[mp & (S >= s0) & (S < s0+20)]) for s0 in range(-90, 100, 20)]
    e = d[f'{t}_exg'][plat & d[f'{t}_valid']]; nd = d[f'{t}_ndsm'][plat & d[f'{t}_valid']]
    diag.append(dict(tarih=t, koridor_kayma_m=float(np.hypot(info['dx'], info['dy'])), dx=info['dx'], dy=info['dy'],
                     platform_nmad_m=float(nmad(dh[mp])), segment_aralik_m=float(np.nanmax(seg)-np.nanmin(seg)),
                     platform_exg_medyan=float(np.median(e)), platform_ndsm_medyan=float(np.median(nd))))
    print(diag[-1])
pickle.dump(dict(VG=VG, unc=unc, slope_rows=slope_rows, seg_rows=seg_rows, sev_vol=sev_vol, diag=diag,
                 cutz=cutz, fillz=fillz), open(OUT+'ek_analiz.pkl', 'wb'))
