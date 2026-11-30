"""
Main application launcher for Play Store Review Analyzer.
Runs the FastAPI server that serves both the REST API and the independent JS/HTML/CSS frontend.
"""
import sys
from pathlib import Path

COMPONENTS_DIR = Path(__file__).resolve().parent
SRC_DIR = COMPONENTS_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

for _p in (COMPONENTS_DIR, SRC_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import os
from src.components.api import run_server

HOST = os.getenv("HOST", "127.0.0.1")
raw_port = os.getenv("PORT", "8000")
try:
    PORT = int(raw_port) if raw_port and raw_port.strip() else 8000
except ValueError:
    PORT = 8000

if __name__ == "__main__":
    run_server(host=HOST, port=PORT)

