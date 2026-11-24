@echo off
title Indian Legal RAG Assistant

echo ==========================================================
echo           Starting Indian Legal RAG Assistant             
echo       (FastAPI Backend 8000 + Streamlit Studio 8501)     
echo ==========================================================

REM Activate venv if present
if exist "legal_rag\Scripts\activate.bat" (
    call legal_rag\Scripts\activate.bat
)

echo [1/2] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "Legal RAG - FastAPI Backend (Port 8000)" cmd /k "if exist legal_rag\Scripts\activate.bat (call legal_rag\Scripts\activate.bat) & python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000"

timeout /t 2 /nobreak >nul

echo [2/2] Launching Streamlit on http://localhost:8501 ...
streamlit run app.py --server.port 8501 --server.headless false

pause
