param(
  [string]$ListenHost = "127.0.0.1",
  [int]$Port = 7860
)

$project = 'D:\language-detection-ml'
$venvPython = Join-Path $project '.venv\Scripts\python.exe'
$app = Join-Path $project 'src\app_gradio.py'
$model = Join-Path $project 'artifacts\language_model.joblib'

if (-not (Test-Path -LiteralPath $venvPython)) {
  Write-Host "Virtual env Python not found at $venvPython" -ForegroundColor Red
  exit 1
}

if (-not (Test-Path -LiteralPath $model)) {
  Write-Warning "Model not found at $model. The app will still start, but predictions will fail until you train/save a model."
}

# Start in a normal window so any firewall prompts are visible
$proc = Start-Process -FilePath $venvPython -ArgumentList @($app,'--model',$model,'--host',$ListenHost,'--port',$Port) -WorkingDirectory $project -WindowStyle Normal -PassThru

Write-Host "Started Gradio app (PID: $($proc.Id)) at http://$ListenHost`:$Port" -ForegroundColor Green
# Try opening the browser
try { Start-Process ("http://{0}:{1}/" -f $ListenHost, $Port) } catch {}
