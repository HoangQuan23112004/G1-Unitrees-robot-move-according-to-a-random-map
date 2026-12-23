@echo off
cd /d "%~dp0"
title G1 demo - close this window to stop
".venv\Scripts\python.exe" -m g1_office_vln_vla.live_demo %*
if errorlevel 1 pause
