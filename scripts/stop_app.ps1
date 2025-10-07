# Stop the running Gradio app based on process path / command line

# Try to find the venv python running app_gradio.py
$stopped = $false
try {
  $procs = Get-WmiObject Win32_Process | Where-Object {
    $_.Name -match 'python.exe' -and $_.CommandLine -like '*app_gradio.py*'
  }
  foreach ($p in $procs) {
    try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop; Write-Host "Stopped PID $($p.ProcessId)" -ForegroundColor Yellow; $stopped = $true } catch {}
  }
} catch {}

# Fallback: stop any python.exe in this project's venv
if (-not $stopped) {
  $venvPath = 'D:\language-detection-ml\.venv\Scripts\python.exe'
  $ps = Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $venvPath }
  foreach ($p in $ps) {
    try { Stop-Process -Id $p.Id -Force -ErrorAction Stop; Write-Host "Stopped PID $($p.Id) from venv" -ForegroundColor Yellow; $stopped = $true } catch {}
  }
}

if (-not $stopped) {
  Write-Host 'No running app process found.' -ForegroundColor DarkGray
}