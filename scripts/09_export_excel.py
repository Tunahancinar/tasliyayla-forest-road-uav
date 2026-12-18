# -*- coding: utf-8 -*-
"""Tüm sonuçları tek Excel dosyasına yazar (yalnız RTK)."""
from config import OUT_DIR, WORK_DIR
OUT_S = str(OUT_DIR) + '/'; WORK_S = str(WORK_DIR) + '/'
import pickle, numpy as np, pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
OUT = OUT_S; F = OUT+'Tasliyayla_yol_deformasyon_sonuclari.xlsx'
R2 = pickle.load(open(OUT+'sonuclar2.pkl', 'rb')); A = R2['ALL']; par = R2['par']
def LAB(k):
    return (k.replace('20200520', '12.05.2020').replace('20200913', '13.09.2020').replace('20201122', '22.11.2020')
             .replace('20210612_RTK', '12.06.2021').replace('20210612', '12.06.2021').replace('20230611_RTK', '11.06.2023').replace('20230611', '11.06.2023'))
SCN = {'ham': 'Ham', 'bant': 'Bant (ana)', 'karma': 'Karma'}
sh = {}
rows = []
for s in ('ham', 'bant', 'karma'):
    for a in A[s]['acc']:
        rows.append({'Senaryo': SCN[s], 'DEM (RTK)': LAB(a['veri']), 'Nokta sayısı': len(a['hatalar']), 'Ortalama hata (m)': a['ortalama'],
                     'Std (m)': a['std'], 'RMSE (m)': a['rmse'], 'Min (m)': a['min'], 'Maks (m)': a['max']})
sh['Dogruluk'] = pd.DataFrame(rows)
sh['Hizalama'] = pd.DataFrame([{'Senaryo': SCN[s], 'DEM (RTK)': LAB(t), 'dx doğu (m)': p['dx'], 'dy kuzey (m)': p['dy'], 'a sabit (m)': p['a'],
                                'b yol boyu eğim (mm/m)': p['b']*10, 'c yana yatma (mm/m)': p['c']*10} for s in ('ham', 'bant', 'karma') for t, p in par[s].items()])
def dodtab(s):
    return [{'Senaryo': SCN[s], 'Dönem': f"{LAB(r['a'])} → {LAB(r['b'])}", 'Gün': r['gun'], 'Alan (m²)': r['alan_m2'], 'σ piksel (m)': r['sigma_piksel'],
             'LoD95 (m)': r['lod95'], 'σ segment (m)': r['sigma_segment'], 'Ortalama Δz (m)': r['ort_dh'], 'Medyan Δz (m)': r['medyan_dh'],
             'P5 Δz (m)': r['p05'], 'P95 Δz (m)': r['p95'], 'Ortalama Δz anlamlı mı (|Δz|>1.96σseg)': r['ort_anlamli'],
             'Aşınım alanı >LoD (m²)': r['asinim_alan_m2'], 'Birikim alanı >LoD (m²)': r['birikim_alan_m2'], 'Aşınım hacmi (m³)': r['asinim_hacim_m3'],
             'Birikim hacmi (m³)': r['birikim_hacim_m3'], 'Net hacim >LoD (m³)': r['net_hacim_m3'], 'Net hacim eşiksiz (m³)': r['net_hacim_esiksiz_m3'],
             'Net hacim belirsizliği ±1.96σseg·A (m³)': r['hacim_belirsizlik_m3'], 'Anlamlı piksel oranı': r['anlamli_oran'],
             'Ortalama hız (mm/yıl)': r['ort_hiz_mm_yil']} for r in A[s]['dod']]
sh['DoD_Hacim_Bant'] = pd.DataFrame(dodtab('bant'))
sh['DoD_Senaryo_Karsilastirma'] = pd.DataFrame(dodtab('ham')+dodtab('bant')+dodtab('karma'))
seg = pd.DataFrame(A['bant']['seg']); seg.columns = [LAB(c).replace('segment', 'Segment s (m)').replace('s_orta', 'Segment orta s (m)') for c in seg.columns]
sh['Segment_10m_Bant'] = seg
rg = pd.DataFrame(A['bant']['rough'])
rg.columns = [c if c in ('segment', 's_orta') else LAB(c.split(' ')[0])+' '+c.split(' ')[1].replace('pürüzlülük_mm', 'pürüzlülük (mm)')
              .replace('iz_derinliği_mm', 'yüzey rölyefi P95−P5 (mm)').replace('enine_eğim_%', 'enine eğim (%)') for c in rg.columns]
sh['Yuzey_Durumu_Bant'] = rg.rename(columns={'segment': 'Segment s (m)', 's_orta': 'Segment orta s (m)'})
sh['Boyuna_Profil_Bant'] = pd.DataFrame({'s (m)': A['bant']['sc'], **{LAB(t)+' kot (m)': v for t, v in A['bant']['prof'].items()}})
M = pickle.load(open(OUT+'m3c2.pkl', 'rb')); m3 = pd.DataFrame(M['summ']); m3['donem'] = m3['donem'].map(LAB)
ren = {'donem': 'Dönem', 'reg_hata': 'Kayıt hatası (m)', 'cekirdek': 'Geçerli çekirdek nokta', 'lod_medyan': 'LoD95 medyan (m)', 'anlamli_oran': 'Anlamlı oran (tümü)'}
for z, zt in (('platform', 'Platform'), ('kazi_tarafi', 'Kazı tarafı'), ('dolgu_tarafi', 'Dolgu tarafı')):
    ren.update({f'{z}_medyan_m': f'{zt} medyan (m)', f'{z}_nmad_m': f'{zt} NMAD (m)', f'{z}_anlamli_oran': f'{zt} anlamlı oran',
                f'{z}_anlamli_pozitif_oran': f'{zt} anlamlı + oran', f'{z}_anlamli_negatif_oran': f'{zt} anlamlı − oran'})
sh['M3C2_Ozet'] = m3.rename(columns=ren)
k = pd.DataFrame(pickle.load(open(OUT+'korelasyon_ozet.pkl', 'rb'))); k['donem'] = k['donem'].map(LAB)
k['yontem'] = k['yontem'].map({'hs': 'Gölgeli DEM (NCC>0,8)', 'orto': 'Ortofoto gradyanı (NCC>0,5)'})
kr = {'yontem': 'Yöntem', 'donem': 'Dönem', 'stabil_n': 'Stabil bant pencere', 'stabil_ds_cm': 'Stabil ds medyan (cm)', 'stabil_dn_cm': 'Stabil dn medyan (cm)',
      'stabil_nmad_ds_cm': 'Stabil NMAD ds (cm)', 'stabil_nmad_dn_cm': 'Stabil NMAD dn (cm)'}
for z, zt in (('platform', 'Platform'), ('kazi', 'Kazı'), ('dolgu', 'Dolgu')):
    kr.update({f'{z}_n': f'{zt} pencere', f'{z}_ds_cm': f'{zt} ds göreli (cm)', f'{z}_dn_cm': f'{zt} dn göreli (cm)', f'{z}_anlamli_oran': f'{zt} anlamlı oran'})
sh['Yatay_Kayma'] = k.rename(columns=kr)
rows = []
for r in pickle.load(open(OUT+'kenar_ozet.pkl', 'rb')):
    row = {'Dönem': LAB(r['donem'])}
    for z, zt in (('dolgu_kreti', 'Dolgu kreti'), ('kazi_topugu', 'Kazı topuğu'), ('genislik', 'Platform genişliği')):
        row[f'{zt} değişim medyan (m)'] = r[f'{z}_medyan_m']; row[f'{zt} NMAD (m)'] = r[f'{z}_nmad_m']
        row[f'{zt} %95 GA alt (m)'] = r[f'{z}_ci95'][0]; row[f'{zt} %95 GA üst (m)'] = r[f'{z}_ci95'][1]
    rows.append(row)
sh['Yol_Kenari_Ozet'] = pd.DataFrame(rows)
E_ = pickle.load(open(OUT+'kenar.pkl', 'rb')); ist = pd.DataFrame({'s (m)': E_['s']})
for t in ['20200520', '20200913', '20201122', '20210612_RTK', '20230611_RTK']:
    ist[f'{LAB(t)} dolgu kreti n (m)'] = E_[t]['sol']; ist[f'{LAB(t)} kazı topuğu n (m)'] = E_[t]['sag']; ist[f'{LAB(t)} genişlik (m)'] = E_[t]['gen']
sh['Yol_Kenari_Istasyon'] = ist
notes = [
 ('Veri', 'Yalnız RTK ölçümleri kullanıldı: 12.05.2020, 13.09.2020, 22.11.2020, 12.06.2021, 11.06.2023. 12.06.2021 PPK ürünleri analizden çıkarıldı. DEM\'ler 5 cm ortak grid (TUREF/TM33, EPSG:5255).'),
 ('Alan', 'Taşlıyayla orman yolu; eksen boyunca s = −90 … +110 m. Yol platformu n = −3,0 … +2,5 m (≈5,5 m, kenarların 0,4–0,5 m içi). +n kazı (yamaç) tarafı, −n dolgu tarafı.'),
 ('Eksen', '5 RTK ortofotosunda en az 3 tarihte yol olarak sınıflanan piksellerden PCA doğrultusu ve 4. derece kıvrımlı eksen.'),
 ('Maske', 'Ağaç/çalı: nDSM > 0,7 m (6 m morfolojik açma), 0,5 m tampon; platformda ayrıca nDSM > 0,4 m dışarıda.'),
 ('Referans', 'Hizalama referansı 12.06.2021 RTK DEM. Farklar ardışık tarihler arasında ve ilk–son tarih için.'),
 ('Senaryo: Ham', 'Georeferans olduğu gibi.'),
 ('Senaryo: Bant (ana)', 'Yolun 7–25 m dışındaki ağaçsız zeminde Nuth & Kääb (2011) yatay kayma + düzlem (a + b·s + c·n). Yol platformu kestirime girmez; kontrol noktaları bağımsız kalır.'),
 ('Senaryo: Karma', 'Yatay kayma ve yana yatma (c) banttan; yol boyu datum (a, b) arazi kontrol noktalarından.'),
 ('LoD95', '1,96 × NMAD; NMAD aynı çiftin stabil banttaki farkından (iki DEM\'in birleşik hatası).'),
 ('σ segment', 'Stabil bantta 10 m segment medyanlarının karesel ortalaması (sistematik hata). Ortalama Δz ve segment anlamlılığı 1,96·σseg ile sınanır.'),
 ('Kontrol noktaları', '12 profil noktası + 3 GNSS noktası; yolun alt kenarı boyunca tek hat. Yana yatmayı sınırlayamaz. Ölçüm tarihi ve YKN kullanımı bilinmiyor.'),
 ('Yüzey durumu', '10 m segment, n = −2,0 … +1,5 m çekirdek şerit; 2. derece eğilim yüzeyinden artıklar: pürüzlülük = NMAD, rölyef = P95 − P5, enine eğim = n katsayısı.'),
 ('M3C2', 'Lague vd. (2013), py4dgeo 1.2.1. Bant hizalı 10 cm DEM\'lerden ağaçsız nokta bulutları; çekirdek nokta 0,5 m grid (2021 RTK yüzeyi), normal yarıçapı 0,5/1,0/1,5 m, silindir yarıçapı 0,5 m, kayıt hatası = σ segment. Bölgeler: platform n −3,0…2,5; kazı n > 2,5; dolgu n < −3,0 (|n| < 15 m).'),
 ('Yatay kayma', 'Faz korelasyonu (1/20 piksel). Gölgeli DEM: 6 yönlü gölgeleme, 10 cm, 3,2 m pencere, 1 m adım, NCC > 0,8. Ortofoto: gradyan büyüklüğü, 5 cm, NCC > 0,5. Kaymalar ds (yol yönü) ve dn (+ kazı tarafı) olarak, stabil banda (|n| ≥ 7 m) göre göreli.'),
 ('Yol kenarı', '1 m istasyon, 0,1 m bölmeli medyan enkesit; merkezden dışa eğimin 18°\'yi ≥ 0,3 m aştığı ilk nokta kenar. Pozitif değişim kenarın kazı (yamaç) yönüne kaydığını gösterir. GA: 10 m blok medyanı bootstrap (2000).'),
 ('Uyarılar', '12.05.2020 DEM\'inin doğu ucu (s > 75 m) blok kenarına yakın. 2023 DEM özgün çözünürlüğü 6,7 cm; 2023 içeren çiftlerde yatay korelasyon stabil hatası 23–44 cm olduğundan yorumlanmamalı.')]
with pd.ExcelWriter(F, engine='openpyxl') as w:
    pd.DataFrame(notes, columns=['Konu', 'Açıklama']).to_excel(w, sheet_name='Notlar', index=False)
    for kk, v in sh.items(): v.to_excel(w, sheet_name=kk, index=False)
wb = load_workbook(F)
for ws in wb:
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name='Times New Roman', size=10, bold=(c.row == 1))
            if isinstance(c.value, float): c.number_format = '0.000' if abs(c.value) < 100 else '0.0'
            if c.row == 1: c.alignment = Alignment(wrap_text=True, vertical='top'); c.fill = PatternFill('solid', fgColor='E7E7E7')
    for i in range(1, ws.max_column+1): ws.column_dimensions[get_column_letter(i)].width = 16
    ws.freeze_panes = 'A2'
n = wb['Notlar']; n.column_dimensions['A'].width = 20; n.column_dimensions['B'].width = 120
for r in n.iter_rows(min_row=2): r[1].alignment = Alignment(wrap_text=True, vertical='top')
wb.save(F); print(wb.sheetnames)

# ---- Additional sheets: variogram uncertainty, slope zones, sediment budget, diagnostics (step 08) ----
import os
if os.path.exists(OUT + 'ek_analiz.pkl'):
    E = pickle.load(open(OUT + 'ek_analiz.pkl', 'rb'))
    def fixdate(df):
        for c in ('donem', 'tarih'):
            if c in df: df[c] = df[c].astype(str).str.replace('20200520', '20200512')
        return df
    vg = []
    for k, v in E['VG'].items():
        for h, g_, n_ in zip(v['h'], v['g'], v['n']):
            vg.append({'donem': k, 'gecikme_m': h, 'yari_varyans_m2': g_, 'cift_sayisi': int(n_)})
    sheets = {'Variogram_Belirsizlik': pd.DataFrame(E['unc']), 'Variogram_Noktalar': pd.DataFrame(vg),
              'Sev_Egim_Ozet': pd.DataFrame(E['slope_rows']), 'Sev_Egim_Segment_10m': pd.DataFrame(E['seg_rows']),
              'Sediment_Butcesi': pd.DataFrame(E['sev_vol']), 'Tani_Testleri_2021ref': pd.DataFrame(E['diag'])}
    with pd.ExcelWriter(F, engine='openpyxl', mode='a', if_sheet_exists='replace') as w:
        for name, df in sheets.items():
            fixdate(df).round(4).to_excel(w, sheet_name=name, index=False)
    print('added sheets:', list(sheets))
