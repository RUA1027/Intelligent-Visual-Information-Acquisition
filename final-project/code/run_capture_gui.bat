@echo off
cd /d "%~dp0"
python lf_capture_gui.py %*
if errorlevel 1 pause
