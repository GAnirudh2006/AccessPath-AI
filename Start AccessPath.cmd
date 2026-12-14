@echo off
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 goto launcher
python -m accesspath.server --open
goto done
:launcher
py -3 -m accesspath.server --open
:done
if errorlevel 1 pause

