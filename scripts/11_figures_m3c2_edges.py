# -*- coding: utf-8 -*-
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
OUT = OUT_S; FIG = OUT+'sekiller/'
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 10, 'axes.edgecolor': '#c2c2c2',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300})
DIV = LinearSegmentedColormap.from_list('div', ['#b23b12', '#f18a59', '#efefef', '#6aabf1', '#0f4a96'])
SH = {'20200520': '12 May 2020', '20200913': '13 Sep 2020', '20201122': '22 Nov 2020', '20210612': '12 Jun 2021',
      '20210612_PPK': '12 Jun 2021', '20210612_RTK': '12 Jun 2021', '20230611': '11 Jun 2023', '20230611_RTK': '11 Jun 2023'}
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
BLUES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
PK = ['20200520_20200913', '20200913_20201122', '20201122_20210612', '20210612_20230611', '20200520_20230611']

# M3C2 haritaları
M = pickle.load(open(OUT+'m3c2.pkl', 'rb')); o = M['out']
fig, axs = plt.subplots(5, 1, figsize=(7.2, 8.2), sharex=True)
for ax, k, let in zip(axs, PK, 'abcde'):
    dd, lod = o[f'dist_{k}'], o[f'lod_{k}']; ok = np.isfinite(dd); sg = ok & (np.abs(dd) > lod)
    ax.scatter(o['S'][ok & ~sg], o['N'][ok & ~sg], s=1.2, c='#d9d9d9', lw=0)
    im = ax.scatter(o['S'][sg], o['N'][sg], s=1.2, c=dd[sg], cmap=DIV, norm=TwoSlopeNorm(0, -0.6, 0.6), lw=0)
    ax.axhspan(-3.0, 2.5, color='none', ec='#666666', lw=0.6, ls='--')
    a, b = k.split('_'); ax.set_title(f'({let}) {SH[a]} – {SH[b]}', loc='left', fontsize=10)
    ax.set_ylabel('n (m)'); ax.set_ylim(-15, 15); ax.invert_yaxis()
axs[-1].set_xlabel('Distance along road axis, s (m)')
cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02); cb.set_label('M3C2 distance (m)')
fig.savefig(FIG+'Fig_M3C2_corridor.png', bbox_inches='tight'); plt.close(fig)

# M3C2 bölge dağılımları
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, (zn, zm, nm), let in zip(axs, [('fill', lambda n: n < -3.0, 'Fill side'), ('plat', lambda n: (n >= -3.0) & (n <= 2.5), 'Road platform'),
                                      ('cut', lambda n: n > 2.5, 'Cut side')], 'abc'):
    data = []
    for k in PK:
        dd = o[f'dist_{k}']; q = np.isfinite(dd) & zm(o['N']); data.append(dd[q])
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color='#191919'))
    for p_, c in zip(bp['boxes'], BLUES): p_.set_facecolor(c); p_.set_edgecolor(c)
    for w in bp['whiskers']+bp['caps']: w.set_color('#666666')
    ax.axhline(0, color='#c2c2c2', lw=1); ax.set_title(f'({let}) {nm}', loc='left', fontsize=10)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(['May–Sep 20', 'Sep–Nov 20', 'Nov 20–Jun 21', 'Jun 21–Jun 23', 'May 20–Jun 23'],
                                                    rotation=45, ha='right', fontsize=7.5)
    ax.grid(axis='y', color='#e7e7e7', lw=0.6)
axs[0].set_ylabel('M3C2 distance (m)')
fig.tight_layout(); fig.savefig(FIG+'Fig_M3C2_zones.png', bbox_inches='tight'); plt.close(fig)

# Yatay kayma vektörleri (gölgeli DEM korelasyonu, stabil banda göre)
K = pickle.load(open(OUT+'korelasyon.pkl', 'rb'))['hs']
pairs = list(K.keys())[:3]
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.0), sharex=True)
for ax, pr, let in zip(axs, pairs, 'abc'):
    r = K[pr]; q = r[:, 6] > 0.8; st = q & (np.abs(r[:, 3]) >= 7)
    ds = r[:, 7]-np.median(r[st, 7]); dn = r[:, 8]-np.median(r[st, 8]); mag = np.hypot(ds, dn)
    sub = q & (np.arange(len(r)) % 2 == 0)
    im = ax.quiver(r[sub, 2], r[sub, 3], ds[sub], dn[sub], mag[sub]*100, cmap='viridis', clim=(0, 10),
                   angles='xy', scale_units='xy', scale=0.02, width=0.0022)
    ax.axhspan(-3.0, 2.5, color='none', ec='#666666', lw=0.6, ls='--')
    ax.set_ylim(15, -15); ax.set_ylabel('n (m)'); ax.set_title(f'({let}) {SH[pr[0]]} – {SH[pr[1]]}', loc='left', fontsize=10)
axs[-1].set_xlabel('Distance along road axis, s (m)')
cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02); cb.set_label('Horizontal displacement (cm)')
fig.savefig(FIG+'Fig_horizontal_displacement.png', bbox_inches='tight'); plt.close(fig)

# Yol kenarları ve genişlik
E = pickle.load(open(OUT+'kenar.pkl', 'rb')); s = E['s']
KEEP = s <= 102   # uçuş bloğu kenarı (s > 102 m) çizimden çıkarıldı
def sm(x, w=5):
    x = np.asarray(x, float).copy(); ok = np.isfinite(x)
    if ok.sum() > 2:   # 10 m'ye kadar boşlukları doğrusal doldur
        idx = np.flatnonzero(ok); xi = np.interp(np.arange(x.size), idx, x[idx]); fill = ok.copy()
        for a_, b_ in zip(idx[:-1], idx[1:]):
            if b_-a_ <= 11: fill[a_:b_+1] = True
        x = np.where(fill, xi, np.nan)
    y = np.convolve(np.nan_to_num(x), np.ones(w)/w, 'same'); c = np.convolve(np.isfinite(x).astype(float), np.ones(w)/w, 'same')
    with np.errstate(invalid='ignore', divide='ignore'): out = y/c
    return np.where(np.isfinite(x) & (c > 0.5), out, np.nan)
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.2), sharex=True)
for t, c in zip(SEQ, BLUES):
    axs[0].plot(s, np.where(KEEP, sm(E[t]['sag']), np.nan), color=c, lw=1.6, label=SH[t])
    axs[1].plot(s, np.where(KEEP, sm(E[t]['sol']), np.nan), color=c, lw=1.6)
    axs[2].plot(s, np.where(KEEP, sm(E[t]['gen']), np.nan), color=c, lw=1.6)
for ax, yl, let in zip(axs, ['Cut-toe position, n (m)', 'Fill-crest position, n (m)', 'Platform width (m)'], 'abc'):
    ax.set_ylabel(yl); ax.set_title(f'({let})', loc='left'); ax.grid(axis='y', color='#e7e7e7', lw=0.6)
axs[-1].set_xlabel('Distance along road axis, s (m)')
axs[0].legend(frameon=False, ncol=5, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.12))
fig.savefig(FIG+'Fig_road_edges_width.png', bbox_inches='tight'); plt.close(fig)
print('ok')
