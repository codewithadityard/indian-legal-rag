#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "       Starting Indian Legal RAG System (Full Stack)     "
echo "=========================================================="

# Optional: activate virtual environment if present
if [ -d "legal_rag/Scripts" ]; then
    source legal_rag/Scripts/activate 2>/dev/null || true
elif [ -d "legal_rag/bin" ]; then
    source legal_rag/bin/activate 2>/dev/null || true
elif [ -d ".venv/bin" ]; then
    source .venv/bin/activate 2>/dev/null || true
elif [ -d "venv/bin" ]; then
    source venv/bin/activate 2>/dev/null || true
fi

# 1. Start FastAPI Backend (Port 8000)
echo "[1/2] Starting FastAPI backend on http://127.0.0.1:8000 ..."
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

# 2. Check and Start Vite React Frontend (Port 5173)
echo "[2/2] Starting React frontend on http://localhost:5173 ..."
cd frontend
if [ ! -d "node_modules" ]; then
    echo "Installing frontend dependencies (first-time setup)..."
    npm install
fi
npm run dev &
FRONTEND_PID=$!
cd ..

echo "=========================================================="
echo " Services started successfully!"
echo " - Backend API:  http://127.0.0.1:8000"
echo " - API Docs:     http://127.0.0.1:8000/docs"
echo " - Frontend UI:  http://localhost:5173"
echo " Press Ctrl+C to stop all services."
echo "=========================================================="

# Clean shutdown handler
cleanup() {
    echo ""
    echo "Shutting down Legal RAG services..."
    kill $BACKEND_PID 2>/dev/null || true
    kill $FRONTEND_PID 2>/dev/null || true
    wait $BACKEND_PID 2>/dev/null || true
    wait $FRONTEND_PID 2>/dev/null || true
    echo "All services stopped."
    exit 0
}

trap cleanup INT TERM

# Wait for background processes
wait
