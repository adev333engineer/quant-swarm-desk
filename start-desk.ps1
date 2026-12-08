$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting Trading AI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "$Root\backend\.venv\Scripts\python.exe" `
  -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" `
  -WorkingDirectory "$Root\backend" -PassThru

Start-Sleep -Seconds 2
Write-Host "Starting Trading AI Frontend on http://localhost:5173 ..." -ForegroundColor Green
Write-Host "Open http://localhost:5173 in your browser. Press Ctrl+C here to stop." -ForegroundColor Yellow

try {
  & npm.cmd run dev --prefix "$Root\frontend"
} finally {
  if ($backend -and -not $backend.HasExited) {
    Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
  }
}
