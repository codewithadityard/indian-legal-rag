#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "          Starting Indian Legal RAG Assistant             "
echo "       (FastAPI Backend 8000 + Streamlit Studio 8501)     "
echo "=========================================================="

# Optional: activate virtual environment if present
if [ -d "legal_rag_env/bin" ]; then
    source legal_rag_env/bin/activate 2>/dev/null || true
elif [ -d "legal_rag/Scripts" ]; then
    source legal_rag/Scripts/activate 2>/dev/null || true
elif [ -d "legal_rag/bin" ]; then
    source legal_rag/bin/activate 2>/dev/null || true
elif [ -d ".venv/bin" ]; then
    source .venv/bin/activate 2>/dev/null || true
elif [ -d "venv/bin" ]; then
    source venv/bin/activate 2>/dev/null || true
fi

# Automatically free ports 8000 and 8501 if previous instances are still running
fuser -k 8000/tcp 2>/dev/null || true
fuser -k 8501/tcp 2>/dev/null || true
sleep 1

echo "[1/2] Starting FastAPI backend on http://127.0.0.1:8000 ..."
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

trap "kill $BACKEND_PID 2>/dev/null || true" EXIT

echo "Waiting for FastAPI backend to finish loading indexes..."
MAX_WAIT=120
ELAPSED=0
while ! curl -sf http://127.0.0.1:8000/api/health >/dev/null 2>&1; do
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "ERROR: FastAPI backend exited unexpectedly."
        exit 1
    fi
    if [ "$ELAPSED" -ge "$MAX_WAIT" ]; then
        echo "WARNING: FastAPI backend did not respond within ${MAX_WAIT}s; launching Streamlit anyway."
        break
    fi
    sleep 1
    ELAPSED=$((ELAPSED + 1))
done

echo "[2/2] Launching Streamlit on http://localhost:8501 ..."
streamlit run app.py --server.port 8501 --server.headless false
