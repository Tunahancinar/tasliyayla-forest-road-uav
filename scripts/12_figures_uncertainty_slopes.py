# -*- coding: utf-8 -*-
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = OUT_S; FIG = OUT+'sekiller/'
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 10, 'axes.edgecolor': '#c2c2c2', 'xtick.color': '#666666',
                     'ytick.color': '#666666', 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
K = pickle.load(open(OUT+'ek_analiz.pkl', 'rb'))
PCOL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
PLAB = ['May–Sep 2020', 'Sep–Nov 2020', 'Nov 2020–Jun 2021', 'Jun 2021–Jun 2023', 'May 2020–Jun 2023']
def sph(h, c0, c1, a1, c2, a2):
    def s(h, c, a): return np.where(h < a, c*(1.5*h/a - 0.5*(h/a)**3), c)
    return c0 + s(h, c1, a1) + s(h, c2, a2)
# Variogram
fig, ax = plt.subplots(figsize=(7.2, 3.2))
hh = np.logspace(np.log10(0.2), np.log10(80), 200)
for (k, v), c, lab in zip(K['VG'].items(), PCOL, PLAB):
    ax.scatter(v['h'], np.sqrt(v['g']), s=18, color=c, zorder=3)
    ax.plot(hh, np.sqrt(sph(hh, *v['p'])), color=c, lw=1.8, label=lab)
ax.set_xscale('log'); ax.set_xlabel('Lag distance (m)'); ax.set_ylabel('√γ(h) (m)')
ax.grid(color='#e7e7e7', lw=0.6); ax.legend(frameon=False, ncol=3, fontsize=8.5, loc='upper left')
fig.savefig(FIG+'Fig_variogram.png', bbox_inches='tight'); plt.close(fig)
# Sediment bütçesi
V = K['sev_vol']; zones = [('kazı', 'Cut slope'), ('platform', 'Road platform'), ('dolgu', 'Fill slope')]
ZC = ['#257de0', '#f2a600', '#00b894']
fig, ax = plt.subplots(figsize=(7.2, 3.2)); x = np.arange(len(V)); w = 0.2
for i, ((z, zl), c) in enumerate(zip(zones, ZC)):
    ax.bar(x+(i-1.5)*w, [r[f'{z}_net_hacim_m3'] for r in V], w*0.9, yerr=[1.96*r[f'{z}_sigma_hacim_m3'] for r in V],
           color=c, label=zl, error_kw=dict(ecolor='#666666', lw=0.8, capsize=2))
ax.bar(x+1.5*w, [r['toplam_net_m3'] for r in V], w*0.9, yerr=[1.96*r['toplam_sigma_m3'] for r in V], color='#666666', label='Total',
       error_kw=dict(ecolor='#191919', lw=0.8, capsize=2))
ax.axhline(0, color='#c2c2c2', lw=1); ax.set_xticks(x); ax.set_xticklabels(PLAB, fontsize=8.5)
ax.set_ylabel('Net volume change (m³)'); ax.grid(axis='y', color='#e7e7e7', lw=0.6); ax.legend(frameon=False, ncol=4, fontsize=8.5)
fig.savefig(FIG+'Fig_sediment_budget.png', bbox_inches='tight'); plt.close(fig)
# Şev eğimi
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
DL = ['12 May 2020', '13 Sep 2020', '22 Nov 2020', '12 Jun 2021', '11 Jun 2023']
sr = K['seg_rows']
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
for t, c, lab in zip(SEQ, PCOL, DL):
    rr = [r for r in sr if r['tarih'] == t]; s = [r['s_orta'] for r in rr]
    axs[0].plot(s, [r['kazi_egim_derece'] for r in rr], color=c, lw=1.8, marker='o', ms=3, label=lab)
    axs[1].plot(s, [r['dolgu_egim_derece'] for r in rr], color=c, lw=1.8, marker='o', ms=3)
axs[0].set_ylabel('Cut-slope angle (°)'); axs[1].set_ylabel('Fill-slope angle (°)'); axs[1].set_xlabel('Distance along road axis, s (m)')
for ax, let in zip(axs, 'ab'): ax.set_title(f'({let})', loc='left'); ax.grid(axis='y', color='#e7e7e7', lw=0.6)
axs[0].legend(frameon=False, ncol=5, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.12))
fig.savefig(FIG+'Fig_slope_angles.png', bbox_inches='tight'); plt.close(fig)
# Tanı
D = K['diag']; lab = ['May 2020', 'Sep 2020', 'Nov 2020', 'Jun 2023']; cc = [PCOL[0], PCOL[1], PCOL[2], PCOL[4]]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, key, yl, let in zip(axs, ['koridor_kayma_m', 'platform_nmad_m', 'segment_aralik_m'],
                            ['Corridor horizontal offset (m)', 'Platform NMAD after\ncorridor alignment (m)', 'Range of 20 m segment\nmedians (m)'], 'abc'):
    ax.bar(range(4), [r[key] for r in D], color=cc, width=0.6); ax.set_xticks(range(4)); ax.set_xticklabels(lab, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(yl, fontsize=9); ax.set_title(f'({let})', loc='left'); ax.grid(axis='y', color='#e7e7e7', lw=0.6)
fig.tight_layout(); fig.savefig(FIG+'Fig_diagnostics_2023.png', bbox_inches='tight'); plt.close(fig)
print('ok')
