@echo off
REM Startup script for Document Intelligence System
REM This script starts both the FastAPI backend and Streamlit frontend

echo.
echo ============================================
echo  Document Intelligence System - Startup
echo ============================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    exit /b 1
)

echo [1/3] Checking dependencies...
pip show fastapi >nul 2>&1
if errorlevel 1 (
    echo ERROR: Required packages not installed
    echo Install with: pip install -r requirements_frontend.txt
    exit /b 1
)

echo [2/3] Starting FastAPI Backend on port 8000...
echo.
start "FastAPI Backend" cmd /k "cd /d %~dp0 && uvicorn backend.fastapi_server:app --host 0.0.0.0 --port 8000 --reload"

echo Waiting 3 seconds for backend to start...
timeout /t 3 /nobreak

echo.
echo [3/3] Starting Streamlit Frontend on an available port...
echo.
start "Streamlit Frontend" cmd /k "cd /d %~dp0 && python run_streamlit.py"

echo.
echo ============================================
echo  Services Starting
echo ============================================
echo.
echo FastAPI Backend:    http://localhost:8000
echo  - API Documentation: http://localhost:8000/docs
echo  - ReDoc: http://localhost:8000/redoc
echo.
echo Streamlit Frontend:  See the port shown in the Streamlit window
echo.
echo Close these windows to stop the services
echo.
