#!/bin/bash
# Startup script for Document Intelligence System
# This script starts both the FastAPI backend and Streamlit frontend

echo ""
echo "============================================"
echo "  Document Intelligence System - Startup"
echo "============================================"
echo ""

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "ERROR: Python is not installed or not in PATH"
    exit 1
fi

echo "[1/3] Checking dependencies..."
python -c "import fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "ERROR: Required packages not installed"
    echo "Install with: pip install -r requirements_frontend.txt"
    exit 1
fi

echo "[2/3] Starting FastAPI Backend on port 8000..."
echo ""
uvicorn backend.fastapi_server:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

echo "Waiting 3 seconds for backend to start..."
sleep 3

echo ""
echo "[3/3] Starting Streamlit Frontend on an available port..."
echo ""
python run_streamlit.py &
FRONTEND_PID=$!

echo ""
echo "============================================"
echo "  Services Starting"
echo "============================================"
echo ""
echo "FastAPI Backend:    http://localhost:8000"
echo "  - API Documentation: http://localhost:8000/docs"
echo "  - ReDoc: http://localhost:8000/redoc"
echo ""
echo "Streamlit Frontend:  See the port shown in the Streamlit output"
echo ""
echo "Press Ctrl+C to stop the services"
echo ""

# Wait for both processes
wait $BACKEND_PID $FRONTEND_PID
