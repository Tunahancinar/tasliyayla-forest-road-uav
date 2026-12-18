# -*- coding: utf-8 -*-
"""Korelasyon ve yol kenarı özetleri (yalnız RTK)."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import numpy as np, pickle
OUT = OUT_S
def nmad(x): x = x[np.isfinite(x)]; return 1.4826*np.median(np.abs(x-np.median(x))) if x.size else np.nan
K = pickle.load(open(OUT+'korelasyon.pkl', 'rb')); summ = []
for kind, thr in (('hs', 0.8), ('orto', 0.5)):
    for (a, b), r in K[kind].items():
        q = r[:, 6] > thr; N = r[:, 3]; st = q & (np.abs(N) >= 7)
        ms, mn = np.median(r[st, 7]), np.median(r[st, 8]); ss, sn = nmad(r[st, 7]), nmad(r[st, 8])
        row = dict(yontem=kind, donem=f'{a[:8]}→{b[:8]}', stabil_n=int(st.sum()), stabil_ds_cm=ms*100, stabil_dn_cm=mn*100,
                   stabil_nmad_ds_cm=ss*100, stabil_nmad_dn_cm=sn*100)
        for zn, zm in (('platform', (N >= -3.0) & (N <= 2.5)), ('kazi', (N > 2.5) & (N < 7)), ('dolgu', (N < -3.0) & (N > -7))):
            m = q & zm; ds = r[m, 7]-ms; dn = r[m, 8]-mn
            sig = (np.abs(ds) > 1.96*ss) | (np.abs(dn) > 1.96*sn)
            row.update({f'{zn}_n': int(m.sum()), f'{zn}_ds_cm': np.median(ds)*100 if m.sum() else np.nan,
                        f'{zn}_dn_cm': np.median(dn)*100 if m.sum() else np.nan, f'{zn}_anlamli_oran': float(sig.mean()) if m.sum() else np.nan})
        summ.append(row)
        print(kind, row['donem'], f"stabil NMAD {ss*100:.1f}/{sn*100:.1f} cm | platform ds {row['platform_ds_cm']:+.1f} dn {row['platform_dn_cm']:+.1f} anl %{100*row['platform_anlamli_oran']:.0f}")
pickle.dump(summ, open(OUT+'korelasyon_ozet.pkl', 'wb'))

E = pickle.load(open(OUT+'kenar.pkl', 'rb')); s = E['s']
pairs = [('20200520', '20200913'), ('20200913', '20201122'), ('20201122', '20210612_RTK'), ('20210612_RTK', '20230611_RTK'), ('20200520', '20230611_RTK')]
rows = []
for a, b in pairs:
    r = dict(donem=f'{a}→{b}')
    for e, nm in (('sol', 'dolgu_kreti'), ('sag', 'kazi_topugu'), ('gen', 'genislik')):
        dd = E[b][e]-E[a][e]; ok = np.isfinite(dd)
        blk = np.array([np.nanmedian(dd[(s >= x) & (s < x+10)]) for x in range(-90, 110, 10)]); blk = blk[np.isfinite(blk)]
        rng = np.random.default_rng(0); bs = [np.median(rng.choice(blk, blk.size)) for _ in range(2000)]
        r[f'{nm}_medyan_m'] = float(np.median(dd[ok])); r[f'{nm}_nmad_m'] = float(nmad(dd))
        r[f'{nm}_ci95'] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    rows.append(r)
    print(r['donem'], ' | '.join(f"{k}: {v:+.2f}" if isinstance(v, float) else f"{k}: [{v[0]:+.2f},{v[1]:+.2f}]" for k, v in r.items() if k != 'donem' and 'nmad' not in k))
pickle.dump(rows, open(OUT+'kenar_ozet.pkl', 'wb'))
