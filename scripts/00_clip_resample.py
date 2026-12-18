# -*- coding: utf-8 -*-
"""
DUBAP Taşlıyayla drone verisi - kırpma ve ortak grid'e yeniden örnekleme
-------------------------------------------------------------------------
1) Klasör seçme penceresi açılır (DEM_ORTO_DUBAP klasörünü seçin).
2) İsteğe bağlı kırpma poligonu sorulur (.shp/.gpkg/.geojson). İptal derseniz
   tüm DEM'lerin ortak (kesişim) alanı kullanılır.
3) Tüm DEM ve ortofotolar aynı koordinat sistemine ve aynı grid'e (varsayılan 5 cm,
   piksel köşeleri hizalı) ortalama yöntemiyle örneklenir, sıkıştırılmış GeoTIFF yazılır.
4) Çıktılar masaüstünde "DUBAP_KIRPILMIS_<çözünürlük>" klasörüne konur.

Veri blok blok işlenir, belleğe tamamı alınmaz. Gereken paketler: rasterio, numpy
(poligon seçilecekse ayrıca pyogrio veya fiona). Eksikse betik kurmayı dener.
"""
import os, re, sys, json, csv, time, shutil, subprocess


def ensure(pkg, imp=None):
    try:
        __import__(imp or pkg)
    except ImportError:
        print(f"[kurulum] {pkg} kuruluyor...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])


ensure("numpy")
ensure("rasterio")

import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.transform import from_origin
from rasterio import features

# ------------------------------- AYARLAR -------------------------------------
RES = 0.05            # çıktı piksel boyutu (m). 0.10 yazarsanız 10 cm olur
BLOCK = 2048          # blok boyutu (piksel); bellek azsa 1024 yapın
DEM_NODATA = -32767.0
# -----------------------------------------------------------------------------


def secim_pencereleri():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    klasor = filedialog.askdirectory(title="DEM_ORTO_DUBAP klasörünü seçin")
    if not klasor:
        sys.exit("Klasör seçilmedi, çıkılıyor.")
    poligon = None
    if messagebox.askyesno("Kırpma poligonu",
                           "Kırpma için bir poligon dosyası (.shp/.gpkg/.geojson) seçmek ister misiniz?\n\n"
                           "Hayır derseniz tüm uçuşların ortak alanı kullanılır."):
        poligon = filedialog.askopenfilename(
            title="Kırpma poligonunu seçin",
            filetypes=[("Vektör", "*.shp *.gpkg *.geojson *.json"), ("Tümü", "*.*")]) or None
    root.destroy()
    return klasor, poligon


def dosyalari_bul(klasor):
    kayitlar = []
    for ad in sorted(os.listdir(klasor)):
        if not ad.lower().endswith((".tif", ".tiff")):
            continue
        m = re.match(r"^(\d{8})", ad)
        if not m:
            continue
        kucuk = ad.lower()
        tur = "DEM" if "dem" in kucuk else ("ORTO" if "orto" in kucuk else None)
        if tur is None:
            continue
        yontem = "PPK" if "ppk" in kucuk else ("RTK" if "rtk" in kucuk else "")
        etiket = "_".join([x for x in (m.group(1), yontem, tur) if x])
        kayitlar.append(dict(yol=os.path.join(klasor, ad), ad=ad, tarih=m.group(1),
                             yontem=yontem, tur=tur, etiket=etiket))
    kayitlar.sort(key=lambda k: (k["tarih"], k["yontem"], k["tur"]))
    return kayitlar


def poligon_oku(yol, hedef_crs):
    try:
        import pyogrio
        gdf_like = pyogrio.read_dataframe(yol)
        gdf_like = gdf_like.to_crs(hedef_crs)
        return [g.__geo_interface__ for g in gdf_like.geometry]
    except ImportError:
        pass
    try:
        import fiona
        from rasterio.warp import transform_geom
        with fiona.open(yol) as f:
            src_crs = f.crs_wkt or f.crs
            return [transform_geom(src_crs, hedef_crs, dict(feat["geometry"])) for feat in f]
    except ImportError:
        ensure("pyogrio"); ensure("geopandas")
        return poligon_oku(yol, hedef_crs)


def main():
    klasor, poligon_yol = secim_pencereleri()
    kayitlar = dosyalari_bul(klasor)
    if not kayitlar:
        sys.exit("Klasörde tarihli DEM/ORTO .tif bulunamadı.")
    demler = [k for k in kayitlar if k["tur"] == "DEM"]
    print(f"{len(kayitlar)} dosya bulundu ({len(demler)} DEM).")

    # Hedef CRS: ilk DEM. Ortak alan: tüm DEM sınırlarının kesişimi
    with rasterio.open(demler[0]["yol"]) as s:
        hedef_crs = s.crs
    from rasterio.warp import transform_bounds
    L, B, R, T = -1e18, -1e18, 1e18, 1e18
    for k in demler:
        with rasterio.open(k["yol"]) as s:
            b = transform_bounds(s.crs, hedef_crs, *s.bounds) if s.crs != hedef_crs else s.bounds
            k["orijinal_cozunurluk_m"] = round(s.res[0], 4)
            L, B, R, T = max(L, b[0]), max(B, b[1]), min(R, b[2]), min(T, b[3])

    geoms = None
    if poligon_yol:
        geoms = poligon_oku(poligon_yol, hedef_crs)
        pb = features.bounds({"type": "GeometryCollection", "geometries": geoms})
        L, B, R, T = max(L, pb[0]), max(B, pb[1]), min(R, pb[2]), min(T, pb[3])
    if L >= R or B >= T:
        sys.exit("Ortak alan boş çıktı. Poligonun DEM'lerle çakıştığını kontrol edin.")

    # Piksel köşelerini RES katlarına hizala (-tap)
    L = np.floor(L / RES) * RES; B = np.floor(B / RES) * RES
    R = np.ceil(R / RES) * RES;  T = np.ceil(T / RES) * RES
    W = int(round((R - L) / RES)); H = int(round((T - B) / RES))
    tr = from_origin(L, T, RES, RES)
    print(f"Ortak grid: {W} x {H} piksel, {RES*100:.0f} cm, alan ~{W*H*RES*RES:,.0f} m2")

    maske = None
    if geoms:
        maske = features.geometry_mask(geoms, out_shape=(H, W), transform=tr, invert=True)

    masaustu = os.path.join(os.path.expanduser("~"), "Desktop")
    if not os.path.isdir(masaustu):
        masaustu = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop")
    cikti = os.path.join(masaustu, f"DUBAP_KIRPILMIS_{int(round(RES*100))}cm")
    os.makedirs(cikti, exist_ok=True)
    print("Çıktı klasörü:", cikti)

    ozet = []
    for k in kayitlar:
        t0 = time.time()
        hedef = os.path.join(cikti, f"{k['etiket']}_{int(round(RES*100))}cm.tif")
        with rasterio.open(k["yol"]) as src:
            k.setdefault("orijinal_cozunurluk_m", round(src.res[0], 4))
            dem = k["tur"] == "DEM"
            if dem:
                nd = src.nodata if src.nodata is not None else DEM_NODATA
                bant = [1]; dtype = "float32"; out_nd = DEM_NODATA
                profil = dict(driver="GTiff", width=W, height=H, count=1, dtype=dtype, crs=hedef_crs,
                              transform=tr, nodata=out_nd, tiled=True, blockxsize=512, blockysize=512,
                              compress="DEFLATE", predictor=3, zlevel=6, BIGTIFF="IF_SAFER")
                vrt_kw = dict(nodata=nd)
            else:
                bant = list(range(1, min(src.count, 4) + 1)); dtype = "uint8"
                profil = dict(driver="GTiff", width=W, height=H, count=len(bant), dtype=dtype,
                              crs=hedef_crs, transform=tr, tiled=True, blockxsize=512, blockysize=512,
                              compress="DEFLATE", predictor=2, zlevel=6, BIGTIFF="IF_SAFER")
                if src.count < 4:
                    profil["nodata"] = 0
                vrt_kw = {}
                if src.nodata is not None:
                    vrt_kw["nodata"] = src.nodata
            with WarpedVRT(src, crs=hedef_crs, transform=tr, width=W, height=H,
                           resampling=Resampling.average, **vrt_kw) as vrt, \
                    rasterio.open(hedef, "w", **profil) as dst:
                if not dem and src.count >= 4:
                    dst.colorinterp = [rasterio.enums.ColorInterp.red, rasterio.enums.ColorInterp.green,
                                       rasterio.enums.ColorInterp.blue, rasterio.enums.ColorInterp.alpha]
                n = 0; s1 = 0.0; s2 = 0.0; zmin = np.inf; zmax = -np.inf
                for r0 in range(0, H, BLOCK):
                    for c0 in range(0, W, BLOCK):
                        win = Window(c0, r0, min(BLOCK, W - c0), min(BLOCK, H - r0))
                        a = vrt.read(bant, window=win)
                        if dem:
                            a = a.astype("float32")
                            gecersiz = (a[0] == nd) | ~np.isfinite(a[0])
                            if maske is not None:
                                gecersiz |= ~maske[r0:r0 + win.height, c0:c0 + win.width]
                            a[0][gecersiz] = out_nd
                            v = a[0][~gecersiz].astype("float64")
                            if v.size:
                                n += v.size; s1 += v.sum(); s2 += (v * v).sum()
                                zmin = min(zmin, v.min()); zmax = max(zmax, v.max())
                        else:
                            if maske is not None:
                                a[:, ~maske[r0:r0 + win.height, c0:c0 + win.width]] = 0
                            if src.count >= 4:
                                a[3] = np.where(a[3] > 127, 255, 0).astype("uint8")
                                n += int((a[3] > 0).sum())
                            else:
                                n += int((a.max(axis=0) > 0).sum())
                        dst.write(a.astype(dtype), window=win)
                dst.build_overviews([2, 4, 8, 16, 32], Resampling.average)
                dst.update_tags(kaynak=k["ad"], tarih=k["tarih"], yontem=k["yontem"])
        sure = time.time() - t0
        boyut = os.path.getsize(hedef) / 1e6
        satir = dict(cikti=os.path.basename(hedef), kaynak=k["ad"], tarih=k["tarih"], yontem=k["yontem"],
                     tur=k["tur"], orijinal_cozunurluk_m=k["orijinal_cozunurluk_m"], cikti_cozunurluk_m=RES,
                     gecerli_alan_m2=round(n * RES * RES, 1), cikti_MB=round(boyut, 1), sure_sn=round(sure, 1))
        if k["tur"] == "DEM" and n:
            ort = s1 / n
            satir.update(z_ort=round(ort, 3), z_std=round(np.sqrt(max(s2 / n - ort * ort, 0)), 3),
                         z_min=round(float(zmin), 3), z_max=round(float(zmax), 3))
        ozet.append(satir)
        print(f"  {satir['cikti']:<32} {boyut:8.1f} MB  {sure:6.1f} sn")

    # Özet tablo ve grid bilgisi
    alanlar = sorted({a for s in ozet for a in s})
    sira = ["cikti", "kaynak", "tarih", "yontem", "tur", "orijinal_cozunurluk_m", "cikti_cozunurluk_m",
            "gecerli_alan_m2", "z_ort", "z_std", "z_min", "z_max", "cikti_MB", "sure_sn"]
    alanlar = [a for a in sira if a in alanlar]
    with open(os.path.join(cikti, "ozet.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, delimiter=";"); w.writeheader(); w.writerows(ozet)
    with open(os.path.join(cikti, "grid.json"), "w", encoding="utf-8") as f:
        json.dump(dict(crs=hedef_crs.to_wkt(), sol=L, alt=B, sag=R, ust=T, res=RES, genislik=W,
                       yukseklik=H, poligon=poligon_yol, kaynak_klasor=klasor), f, ensure_ascii=False, indent=2)
    # Küçük yardımcı dosyaları da kopyala (arazi noktaları, uçuş bilgisi)
    for ad in os.listdir(klasor):
        if ad.lower().endswith((".txt", ".xlsx", ".csv")):
            shutil.copy2(os.path.join(klasor, ad), os.path.join(cikti, ad))
    print("\nBitti. Çıktılar:", cikti)
    try:
        os.startfile(cikti)
    except Exception:
        pass


if __name__ == "__main__":
    main()
