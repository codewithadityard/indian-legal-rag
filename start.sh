#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "          Starting Indian Legal RAG Assistant             "
echo "       (FastAPI Backend 8000 + Streamlit Studio 8501)     "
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

echo "[1/2] Starting FastAPI backend on http://127.0.0.1:8000 ..."
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

trap "kill $BACKEND_PID 2>/dev/null || true" EXIT

sleep 2

echo "[2/2] Launching Streamlit on http://localhost:8501 ..."
streamlit run app.py --server.port 8501 --server.headless false
