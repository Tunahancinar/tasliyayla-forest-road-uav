# -*- coding: utf-8 -*-
"""Görüntü korelasyonu ile yatay yer değiştirme (ortofoto gradyanı ve çok yönlü gölgeli DEM)."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import sys, json, pickle
import numpy as np, cv2, rasterio
from skimage.registration import phase_cross_correlation
import coreg
from coreg import shift, nmad
from common import TAGS, dem_path, orto_path

OUT = OUT_S
SEQ = ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']
PAIRS = list(zip(SEQ[:-1], SEQ[1:])) + [(SEQ[0], SEQ[-1])]
par = json.load(open(WORK_S + 'coreg_senaryo.json'))['bant']
d10 = dict(np.load(WORK_S + 'd10.npz')); NC10 = np.load(WORK_S + 'NC.npy'); S10 = np.load(WORK_S + 'S.npy')
with rasterio.open(dem_path(TAGS[0])) as s: H, W, tr = s.height, s.width, s.transform

# yerel yol yönü birim vektörleri (harita koordinatında): S ve NC gradyanları
gSy, gSx = np.gradient(S10); gNy, gNx = np.gradient(NC10)
# satır aşağı arttığı için kuzey bileşeni -gy
def unit(gx, gy):
    e, n = gx, -gy; L = np.hypot(e, n)+1e-9; return e/L, n/L
uS = unit(gSx, gSy); uN = unit(gNx, gNy)

def run(kind):
    if kind == 'orto':
        R = 0.05; win = 64; stp = 20; coreg.R = R
        sc = 2; NC = cv2.resize(NC10, (W, H)); S = cv2.resize(S10, (W, H))
    else:
        R = 0.1; win = 32; stp = 10; coreg.R = R; sc = 1; NC = NC10; S = S10
    cor = (np.abs(NC) < 15) & (S > -90) & (S < 110)
    rr, cc = np.nonzero(cor); r0, r1, c0, c1 = rr.min(), rr.max()+1, cc.min(), cc.max()+1
    IM = {}; VM = {}
    for t in SEQ:
        p = par[t]
        if kind == 'orto':
            with rasterio.open(orto_path(t)) as s:
                o = s.read(window=rasterio.windows.Window(c0, r0, c1-c0, r1-r0)).astype('float32')
            g = (o[0]+o[1]+o[2])/3; a = o[3] > 200
            # aydınlatma farkına dayanıklı: gradyan büyüklüğü
            g = cv2.GaussianBlur(g, (0, 0), 1.0)
            im = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
            im[~a] = np.nan
        else:
            z = d10[f'{t}_z'].copy()
            zf = np.where(np.isfinite(z), z, np.nanmedian(z)).astype('float32')
            gy, gx = np.gradient(zf, R); sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
            hs = np.zeros_like(zf)
            for az in (0, 90, 180, 270, 45, 135):   # çok yönlü gölgeleme
                A = np.radians(az); e = np.radians(45)
                hs += np.sin(e)*np.cos(sl)+np.cos(e)*np.sin(sl)*np.cos(A-asp)
            hs[~np.isfinite(z)] = np.nan; im = hs[r0:r1, c0:c1]
        # DEM'den gelen yatay hizalama kaymasını uygula
        if p['dx'] or p['dy']: im = shift(im, p['dx'], p['dy'])
        IM[t] = im
    tree = {t: cv2.dilate((d10[f'{t}_ndsm'] > 0.7).astype('uint8'), np.ones((11, 11), np.uint8)) for t in SEQ}
    if kind == 'orto': tree = {t: cv2.resize(v, (W, H), interpolation=cv2.INTER_NEAREST)[r0:r1, c0:c1] > 0 for t, v in tree.items()}
    else: tree = {t: v[r0:r1, c0:c1] > 0 for t, v in tree.items()}
    Sc, Nc = S[r0:r1, c0:c1], NC[r0:r1, c0:c1]
    res = {}
    for a, b in PAIRS:
        A_, B_ = IM[a], IM[b]; rows = []
        for i in range(0, A_.shape[0]-win, stp):
            for j in range(0, A_.shape[1]-win, stp):
                ci, cj = i+win//2, j+win//2
                if not cor[r0+ci*(1 if kind == 'hs' else 1), c0+cj] if kind == 'hs' else not cor[r0+ci, c0+cj]: continue
                pa = A_[i:i+win, j:j+win]; pb = B_[i:i+win, j:j+win]
                if not (np.isfinite(pa).all() and np.isfinite(pb).all()): continue
                if (tree[a][i:i+win, j:j+win].mean() > 0.2) or (tree[b][i:i+win, j:j+win].mean() > 0.2): continue
                if pa.std() < 1e-3 or pb.std() < 1e-3: continue
                sh, err, _ = phase_cross_correlation(pa, pb, upsample_factor=20, normalization=None)
                # sh: b'yi a'ya taşıyan kayma (satır, sütun). b'deki özellik a'ya göre -sh kadar yer değiştirmiş
                dr, dc = -sh[0], -sh[1]
                if abs(dr) > win/4 or abs(dc) > win/4: continue
                Mt = np.float32([[1, 0, -dc], [0, 1, -dr]])
                pbw = cv2.warpAffine(pb.astype('float32'), Mt, (win, win), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                q = slice(win//8, -win//8)
                ncc = np.corrcoef(pa[q, q].ravel(), pbw[q, q].ravel())[0, 1]
                dE, dN = dc*R, -dr*R
                rows.append((ci, cj, Sc[ci, cj], Nc[ci, cj], dE, dN, ncc))
        rows = np.array(rows)
        # yol yönüne izdüşüm
        ii = (rows[:, 0]//sc + r0//sc).astype(int) if kind == 'orto' else (rows[:, 0]+r0).astype(int)
        jj = (rows[:, 1]//sc + c0//sc).astype(int) if kind == 'orto' else (rows[:, 1]+c0).astype(int)
        es, ns = uS[0][ii, jj], uS[1][ii, jj]; en, nn = uN[0][ii, jj], uN[1][ii, jj]
        ds = rows[:, 4]*es+rows[:, 5]*ns; dn = rows[:, 4]*en+rows[:, 5]*nn
        res[(a, b)] = np.column_stack([rows, ds, dn])
        print(kind, a, b, len(rows), 'pencere; NCC medyan %.2f' % np.median(rows[:, 6]))
    return res

ALL = {k: run(k) for k in ('orto', 'hs')}
pickle.dump(ALL, open(OUT+'korelasyon.pkl', 'wb'))
