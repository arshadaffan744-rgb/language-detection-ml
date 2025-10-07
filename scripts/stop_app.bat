@echo off
setlocal
powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0stop_app.ps1"
endlocal
