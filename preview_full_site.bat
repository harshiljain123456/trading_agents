@echo off
rem Builds ONE html file with the full website preview (all Nifty 500 stocks): site_preview_full.html
rem Uses a scratch folder, so your real paper book, journal and site\ are NOT touched.
rem Needs internet (downloads ~500 stocks from Yahoo): about 10-20 minutes.
cd /d "%~dp0"
if not exist preview_build mkdir preview_build
echo Building the full preview - please wait (10-20 minutes) ...
python main.py --market nse --real --universe nifty50 --daily-signal --scan-universe nifty500 --profile-budget 60 --paper-dir preview_build\paper --site-dir preview_build\site --log-level WARNING > preview_build\build_log.txt 2>&1
if errorlevel 1 goto failed
python scripts\make_preview_html.py preview_build\site site_preview_full.html
if errorlevel 1 goto failed
echo Done: site_preview_full.html - opening it now.
start "" "site_preview_full.html"
pause
exit /b 0
:failed
echo FAILED - open preview_build\build_log.txt and send me the last lines.
pause
exit /b 1
