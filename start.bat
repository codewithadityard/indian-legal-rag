@echo off
title Indian Legal RAG System

echo ==========================================================
echo        Starting Indian Legal RAG System (Full Stack)     
echo ==========================================================

REM Activate venv if present
if exist "legal_rag\Scripts\activate.bat" (
    call legal_rag\Scripts\activate.bat
)

echo [1/2] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "Legal RAG - FastAPI Backend (Port 8000)" cmd /k "python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000 --reload"

echo [2/2] Starting React frontend on http://localhost:5173 ...
if not exist "frontend\node_modules\" (
    echo Installing frontend dependencies...
    cd frontend && call npm install && cd ..
)
start "Legal RAG - React Frontend (Port 5173)" cmd /k "cd frontend && npm run dev"

echo ==========================================================
echo  Services started in dedicated terminal windows!
echo  - Backend API:  http://127.0.0.1:8000
echo  - API Docs:     http://127.0.0.1:8000/docs
echo  - Frontend UI:  http://localhost:5173
echo ==========================================================
pause
