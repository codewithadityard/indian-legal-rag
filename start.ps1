Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "       Starting Indian Legal RAG System (Full Stack)     " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Activate venv if present
if (Test-Path "legal_rag\Scripts\Activate.ps1") {
    & "legal_rag\Scripts\Activate.ps1"
}

Write-Host "[1/2] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Yellow
$backend = Start-Process powershell -ArgumentList "-NoExit", "-Command", "Write-Host 'FastAPI Backend (Port 8000)' -ForegroundColor Green; python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000 --reload" -PassThru

Write-Host "[2/2] Starting React frontend on http://localhost:5173 ..." -ForegroundColor Yellow
if (-not (Test-Path "frontend\node_modules")) {
    Write-Host "Installing frontend dependencies (first-time setup)..." -ForegroundColor Gray
    Push-Location frontend
    npm install
    Pop-Location
}
$frontend = Start-Process powershell -ArgumentList "-NoExit", "-Command", "Write-Host 'Vite React Frontend (Port 5173)' -ForegroundColor Green; cd frontend; npm run dev" -PassThru

Write-Host "==========================================================" -ForegroundColor Green
Write-Host " Services started in dedicated terminal windows!" -ForegroundColor Green
Write-Host " - Backend API:  http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host " - API Docs:     http://127.0.0.1:8000/docs" -ForegroundColor Cyan
Write-Host " - Frontend UI:  http://localhost:5173" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Green
