"""
Main application launcher for Play Store Review Analyzer.
Runs the FastAPI server that serves both the REST API and the independent JS/HTML/CSS frontend.
"""
import os
from src.components.config import PROJECT_ROOT
from src.components.api import run_server

HOST = os.getenv("HOST", "127.0.0.1")
raw_port = os.getenv("PORT", "8000")
try:
    PORT = int(raw_port) if raw_port and raw_port.strip() else 8000
except ValueError:
    PORT = 8000

if __name__ == "__main__":
    run_server(host=HOST, port=PORT)

