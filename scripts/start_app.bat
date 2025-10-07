@echo off
setlocal
REM Forward all args to the PowerShell script
powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0start_app.ps1" %*
endlocal
