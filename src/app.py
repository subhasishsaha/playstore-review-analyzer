"""
Re-export module for src.components.app.
"""
from src.components.app import *
from src.components.app import run_server, HOST, PORT

if __name__ == "__main__":
    run_server(host=HOST, port=PORT)
