@echo off
rem Packs the already-built full preview (preview_build\site, all Nifty 500 stocks) into ONE html file and opens it.
rem Takes a few seconds. Run preview_full_site.bat first if preview_build\site does not exist.
cd /d "%~dp0"
if not exist preview_build\site\index.html (
  echo No full preview built yet - run preview_full_site.bat first.
  pause
  exit /b 1
)
python scripts\make_preview_html.py preview_build\site site_preview_full.html
if errorlevel 1 (
  echo FAILED - send me a screenshot of this window.
  pause
  exit /b 1
)
start "" "site_preview_full.html"
