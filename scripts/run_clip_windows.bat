@echo off
chcp 65001 >nul
title DUBAP kirpma ve yeniden ornekleme
cd /d "%~dp0"
set "PY="
set "PIPEK="

rem Calisan bir Python bulana kadar sirayla dene
for %%P in (
  "%USERPROFILE%\.venv\Scripts\python.exe"
  "%USERPROFILE%\anaconda3\python.exe"
  "%USERPROFILE%\miniconda3\python.exe"
  "%LOCALAPPDATA%\anaconda3\python.exe"
  "C:\ProgramData\anaconda3\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
) do (
  if not defined PY if exist %%P (
    %%P -c "import sys" >nul 2>nul && set "PY=%%~P"
  )
)
if not defined PY (
  for /f "delims=" %%E in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%E"
)
if not defined PY (
  for /f "delims=" %%E in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%E"
)
if not defined PY (
  if exist "C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe" (
    set "PY=C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe"
    set "PIPEK=--user"
  )
)
if not defined PY (
  echo Calisan bir Python bulunamadi.
  echo python.org adresinden Python 3.12 kurun ve kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
  pause
  exit /b 1
)

echo Kullanilan Python: "%PY%"
echo Gerekli paketler kontrol ediliyor. Ilk seferde 1-2 dakika surebilir, pencereyi KAPATMAYIN...
"%PY%" -m pip install --no-cache-dir --disable-pip-version-check %PIPEK% numpy rasterio
if errorlevel 1 (
  echo Paket kurulumu basarisiz oldu. Internet baglantisini kontrol edip tekrar deneyin.
  pause
  exit /b 1
)
echo.
"%PY%" "%~dp000_clip_resample.py"
echo.
pause
