Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "          Starting Indian Legal RAG Assistant             " -ForegroundColor Cyan
Write-Host "       (FastAPI Backend 8000 + Streamlit Studio 8501)     " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Activate venv if present
if (Test-Path "legal_rag\Scripts\Activate.ps1") {
    & "legal_rag\Scripts\Activate.ps1"
}

Write-Host "[1/2] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Yellow
$backend = Start-Process powershell -ArgumentList "-NoExit", "-Command", "Write-Host '=== Legal RAG FastAPI Backend (Port 8000) ===' -ForegroundColor Green; if (Test-Path 'legal_rag\Scripts\Activate.ps1') { & 'legal_rag\Scripts\Activate.ps1' }; python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000" -PassThru

Start-Sleep -Seconds 2

Write-Host "[2/2] Launching Streamlit on http://localhost:8501 ..." -ForegroundColor Green
streamlit run app.py --server.port 8501 --server.headless false
