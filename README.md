# Separating forest road deterioration from survey artefacts in multi-temporal UAV monitoring

Analysis code for the article

> Çınar, T., Türk, Y., Alkan, E., Aydın, A. Separating forest road deterioration from survey artefacts in multi-temporal UAV monitoring. *Manuscript submitted to Croatian Journal of Forest Engineering.*

A 200 m section of the unpaved forest road 001 of the Taşlıyayla Forest Management Sub-Directorate (Bolu, Türkiye) was surveyed five times between May 2020 and June 2023 with a DJI Phantom 4 RTK. The scripts co-register the DEMs on stable off-road terrain, compute DEM of difference (DoD) with a 95% level of detection, variogram-based uncertainty of the mean change, M3C2 distances, horizontal displacements from phase correlation, road edge positions, slope angles, a zone-based sediment budget and six diagnostic tests that separate genuine road change from survey deformation.

## Repository structure

```
scripts/
  config.py                         paths (override with environment variables, see below)
  common.py                         raster and GCP readers
  coreg.py                          Nuth and Kääb co-registration, road axis and corridor tools
  00_clip_resample.py               clip all DEMs/orthophotos to a common 5 cm grid (Windows: run_clip_windows.bat)
  01_prepare_layers.py              10 cm layers: elevation, validity, nDSM (Eq. 1), ExG (Eq. 2)
  02_road_axis_coregistration.py    road mask, curvilinear axis (s, n), three co-registration scenarios (Eqs. 3-4)
  03_dod_scenarios.py               GCP accuracy (Eqs. 5-6), DoD, LoD95 and volumes (Eqs. 7-9), profiles, segments
  04_m3c2.py                        M3C2 distances by corridor zone (Eq. 13)
  05_image_correlation.py           phase correlation of hillshades and orthophoto gradients (Eq. 14)
  06_road_edges.py                  cut toe, fill crest and platform width on 1 m cross-sections
  07_summaries.py                   summaries of correlation and edge results
  08_uncertainty_slopes_diagnostics.py  variogram uncertainty (Eqs. 10-12), slope zones, sediment budget, diagnostics
  09_export_excel.py                all results in one Excel workbook
  10_figures_dod_profiles.py        figures of DoD, segments, profiles, cross-sections, surface condition
  11_figures_m3c2_edges.py          figures of M3C2, displacement vectors and road edges
  12_figures_uncertainty_slopes.py  figures of variograms, slope angles, sediment budget and diagnostics
  13_figure_01_location_map.py      location map (needs Google Earth screenshots, see the script header)
data/gcp/                           ground control points (TUREF/TM33, EPSG:5255)
```

Run the scripts from the `scripts/` folder in numerical order. Steps 04 to 06 only need the outputs of steps 01 to 03; step 08 needs step 06.

## Data

The clipped 5 cm DEMs and orthophotos (about 2 GB) are not stored in this repository. Place them in `data/clipped_5cm/` with the names `<tag>_DEM_5cm.tif`, `<tag>_ORTO_5cm.tif` and `grid.json` as written by `00_clip_resample.py`, where `<tag>` is one of

| Tag | Survey date |
| --- | --- |
| 20200520 | 12 May 2020 (the original products keep the tag 20200520) |
| 20200913 | 13 September 2020 |
| 20201122 | 22 November 2020 |
| 20210612_RTK | 12 June 2021 (reference) |
| 20230611_RTK | 11 June 2023 |

The data are available from the corresponding author on reasonable request.

Paths can be changed without editing the code:

```
export TASLIYAYLA_DATA=/path/to/clipped_5cm
export TASLIYAYLA_WORK=/path/to/work
export TASLIYAYLA_OUT=/path/to/output
```

## Installation

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd scripts
python 01_prepare_layers.py
python 02_road_axis_coregistration.py
...
```

The code was run with Python 3.11 to 3.13. Some inline comments and Excel sheet names are in Turkish.

## Notes

* The Google Earth imagery used in Fig. 1 (a, b) cannot be redistributed. The script header explains how to capture the same views.
* The RMSE at the GCPs describes the fit of each model to its own control, since the GCPs were used in the photogrammetric processing.

## Licence

MIT, see `LICENSE`. Please cite the article when using the code (`CITATION.cff`).

## Acknowledgements

Supported by the Düzce University Scientific Research Projects Coordination Unit (DÜBAP), project number 2022.02.02.1339.
