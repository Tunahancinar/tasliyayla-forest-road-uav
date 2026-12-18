# -*- coding: utf-8 -*-
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
OUT = OUT_S; FIG = OUT+'sekiller/'
import os; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 10, 'axes.edgecolor': '#c2c2c2',
                     'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
R2 = pickle.load(open(OUT+'sonuclar2.pkl', 'rb')); A = R2['ALL']; res = A['bant']
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
LAB = {'20200520': '12 May 2020', '20200913': '13 Sep 2020', '20201122': '22 Nov 2020',
       '20210612_RTK': '12 Jun 2021', '20230611_RTK': '11 Jun 2023'}
SHORT = {k: v.replace(' (PPK)', '').replace(' (RTK)', '') for k, v in LAB.items()}
BLUES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
DIV = LinearSegmentedColormap.from_list('div', ['#b23b12', '#f18a59', '#efefef', '#6aabf1', '#0f4a96'])
z = np.load(OUT+'serit_bant.npz'); S = z['S']; NC = z['NC']
PAIRS = [(r['a'], r['b']) for r in res['dod']]

def strip_grid(v, ds=0.1, smin=-90, smax=110, nmin=-3.0, nmax=2.5):
    m = np.isfinite(v) & (S >= smin) & (S < smax) & (NC >= nmin) & (NC <= nmax)
    sb = np.arange(smin, smax+ds/2, ds); nb = np.arange(nmin, nmax+ds/2, ds)
    s_, _, _ = np.histogram2d(NC[m], S[m], bins=[nb, sb], weights=v[m]); c_, _, _ = np.histogram2d(NC[m], S[m], bins=[nb, sb])
    with np.errstate(invalid='ignore'): g = s_/c_
    return g, sb, nb

# Şekil 1: DoD şeritleri (LoD altı gri)
fig, axs = plt.subplots(len(PAIRS), 1, figsize=(7.2, 1.25*len(PAIRS)+0.6), sharex=True)
for ax, (a, b), rw, let in zip(axs, PAIRS, res['dod'], 'abcde'):
    g, sb, nb = strip_grid(z[f'dod_{a[:8]}_{b[:8]}'])
    sig = np.where(np.abs(g) > rw['lod95'], g, np.nan)
    ax.imshow(np.where(np.isfinite(g), 1, np.nan), cmap=LinearSegmentedColormap.from_list('g', ['#d9d9d9', '#d9d9d9']),
              extent=[sb[0], sb[-1], nb[-1], nb[0]], aspect='auto', interpolation='nearest')
    im = ax.imshow(sig, cmap=DIV, norm=TwoSlopeNorm(0, -0.6, 0.6), extent=[sb[0], sb[-1], nb[-1], nb[0]], aspect='auto',
                   interpolation='nearest')
    ax.set_ylabel('n (m)'); ax.set_title(f'({let}) {SHORT[a]} – {SHORT[b]}', loc='left', fontsize=10)
axs[-1].set_xlabel('Distance along road axis, s (m)')
cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02); cb.set_label('Elevation change (m)')
fig.savefig(FIG+'Fig_DoD_road_strip.png', bbox_inches='tight'); plt.close(fig)

# Şekil 2: boyuna profil, 2020-05'e göre fark
sc = res['sc']; P = res['prof']
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.axhline(0, color='#c2c2c2', lw=1)
for t, c in zip(SEQ[1:], BLUES[1:]):
    ax.plot(sc, P[t]-P['20200520'], color=c, lw=2, label=SHORT[t])
ax.set_xlabel('Distance along road axis, s (m)'); ax.set_ylabel('Elevation change relative to 12 May 2020 (m)')
ax.grid(axis='y', color='#e7e7e7', lw=0.6); ax.legend(frameon=False, ncol=4, loc='upper left', fontsize=9)
fig.savefig(FIG+'Fig_longitudinal_profile.png', bbox_inches='tight'); plt.close(fig)

# Şekil 3: segment ısı haritası
seg = res['seg']; keys = [f'{a[:8]}→{b[:8]}' for a, b in PAIRS]
Mx = np.array([[r[k] for r in seg] for k in keys]); Sg = np.array([[r[k+' anlamlı'] == 'evet' for r in seg] for k in keys])
fig, ax = plt.subplots(figsize=(7.2, 2.6))
im = ax.imshow(Mx, cmap=DIV, norm=TwoSlopeNorm(0, -0.5, 0.5), aspect='auto',
               extent=[seg[0]['s_orta']-5, seg[-1]['s_orta']+5, len(keys)-0.5, -0.5])
for i in range(len(keys)):
    for j, r in enumerate(seg):
        if Sg[i, j]: ax.add_patch(plt.Rectangle((r['s_orta']-5, i-0.5), 10, 1, fill=False, ec='#191919', lw=1.2))
ax.set_yticks(range(len(keys))); ax.set_yticklabels([f'{SHORT[a]} – {SHORT[b]}' for a, b in PAIRS], fontsize=8.5)
ax.set_xlabel('Distance along road axis, s (m)')
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label('Mean change (m)')
fig.savefig(FIG+'Fig_segment_change.png', bbox_inches='tight'); plt.close(fig)

# Şekil 4: yüzey bozulması (pürüzlülük, tekerlek izi) - tarih başına segment dağılımı
rough = res['rough']
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8))
for ax, kk, yl, let in zip(axs, ['pürüzlülük_mm', 'iz_derinliği_mm', 'enine_eğim_%'],
                            ['Surface roughness (mm)', 'Surface relief P95–P5 (mm)', 'Cross slope (%)'], 'abc'):
    data = [np.array([r[f'{t} {kk}'] for r in rough], float) for t in SEQ]
    data = [x[np.isfinite(x)] for x in data]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color='#191919'))
    for p_, c in zip(bp['boxes'], BLUES): p_.set_facecolor(c); p_.set_edgecolor(c)
    for w in bp['whiskers']+bp['caps']: w.set_color('#666666')
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([SHORT[t][-8:] if len(SHORT[t]) > 8 else SHORT[t] for t in SEQ], rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(yl); ax.set_title(f'({let})', loc='left'); ax.grid(axis='y', color='#e7e7e7', lw=0.6)
fig.tight_layout(); fig.savefig(FIG+'Fig_surface_condition.png', bbox_inches='tight'); plt.close(fig)

# Şekil 5: enkesitler
xs = res['xs']; st = list(xs.keys())
fig, axs = plt.subplots(len(st), 1, figsize=(7.2, 1.6*len(st)+0.4), sharex=True)
for ax, s0, let in zip(axs, st, 'abcde'):
    base = np.nanmin(xs[s0]['20210612_RTK'])
    for t, c in zip(SEQ, BLUES):
        x = xs[s0]['n']; y = xs[s0][t].copy(); ok = np.isfinite(y)
        if ok.sum() > 2:   # 3 m'ye kadar olan boşlukları (ağaç maskesi) doğrusal doldur
            yi = np.interp(x, x[ok], y[ok]); idx = np.flatnonzero(ok)
            gap = np.zeros_like(ok)
            for a_, b_ in zip(idx[:-1], idx[1:]):
                if 1 < b_-a_ <= 30: gap[a_+1:b_] = True
            y = np.where(ok | gap, yi, np.nan)
        ax.plot(x, y-base, color=c, lw=1.6, label=SHORT[t])
    ax.axvspan(R2['NMIN'], R2['NMAX'], color='#f2f2f2', zorder=0)
    ax.set_title(f'({let}) s = {s0} m', loc='left', fontsize=10); ax.set_ylabel('Relative elev. (m)')
axs[-1].set_xlabel('Distance from road axis, n (m)')
axs[0].legend(frameon=False, ncol=5, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.15))
fig.savefig(FIG+'Fig_cross_sections.png', bbox_inches='tight'); plt.close(fig)

# Şekil 6: doğruluk - kontrol noktası hataları, üç senaryo (renk = tarih)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
TL = SEQ
DCOL = BLUES
for ax, scn, let, nm in zip(axs, ['ham', 'bant', 'karma'], 'abc', ['Raw', 'Off-road stable band', 'Hybrid']):
    acc = {a['veri']: a['hatalar'] for a in A[scn]['acc']}
    for i, (t, c) in enumerate(zip(TL, DCOL)):
        e = acc[t]; ax.scatter(np.full(e.size, i)+np.linspace(-0.2, 0.2, e.size), e, s=16, color=c, ec='white', lw=0.5)
        ax.plot([i-0.3, i+0.3], [np.sqrt((e**2).mean())]*2, color='#191919', lw=1.2)
    ax.axhline(0, color='#c2c2c2', lw=1); ax.set_xticks(range(len(TL)))
    ax.set_xticklabels(['May 2020', 'Sep 2020', 'Nov 2020', 'Jun 2021', 'Jun 2023'], rotation=45, ha='right', fontsize=7.5)
    ax.set_title(f'({let}) {nm}', loc='left', fontsize=10); ax.grid(axis='y', color='#e7e7e7', lw=0.6)
axs[0].set_ylabel('DEM − checkpoint elevation (m)')
fig.tight_layout(); fig.savefig(FIG+'Fig_checkpoint_accuracy.png', bbox_inches='tight'); plt.close(fig)
print('ok')
