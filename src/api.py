"""
Re-export module for src.components.api.
"""
from src.components.api import *
from src.components.api import (
    app,
    run_server,
    lifespan,
    AnalyzeRequest,
    CachedStaticFiles,
    health_check,
    get_models,
    analyze,
)

if __name__ == "__main__":
    run_server(port=8000)
