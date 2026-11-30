"""
Configuration and constants for Play Store Review Analyzer.
"""
import os
from pathlib import Path

# Load environment variables from .env file if dotenv is available
try:
    from dotenv import load_dotenv
    _ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
    if _ENV_PATH.is_file():
        load_dotenv(dotenv_path=_ENV_PATH)
    else:
        load_dotenv()
except ImportError:
    load_dotenv = None

try:
    from google_play_scraper import Sort
    SORT_OPTIONS = {
        "Most Relevant": Sort.MOST_RELEVANT,
        "Newest": Sort.NEWEST,
    }
except ImportError:
    SORT_OPTIONS = {
        "Most Relevant": 1,
        "Newest": 2,
    }

# Ollama & LLM Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "").strip() or "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip() or "qwen3.5:0.8b"
MAX_REVIEWS_PER_LABEL_SUGGESTION = 3
MAX_REVIEWS_PER_LABEL_ANALYSIS = 10

# Hugging Face Model Repository
HF_MODEL_REPO_ID = "ssaha007/playstore-models"
HF_MLB_FILE = "ensemble_models/multilabel_binarizer.pkl"
HF_ENSEMBLE_FILE = "ensemble_models/ensemble_model.pkl"
HF_TFIDF_FILE = "ensemble_models/tfidf.pkl"
HF_SENTIMENT_WEIGHTS_FILE = "sentiment_model/best_model_state.bin"

# RoBERTa Configuration
BASE_ROBERTA_MODEL = os.getenv("ROBERTA_MODEL_PATH", "").strip() or "roberta-base"
SENTIMENT_BATCH_SIZE = 32
MAX_SEQUENCE_LENGTH = 256


try:
    DEFAULT_REVIEW_COUNT = int(os.getenv("DEFAULT_REVIEW_COUNT", "100").strip() or 100)
except (ValueError, TypeError):
    DEFAULT_REVIEW_COUNT = 100

DEFAULT_LANG = os.getenv("DEFAULT_LANG", "en").strip() or "en"
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "us").strip() or "us"

# UI Display
DISPLAY_COLUMNS = ['userName', 'content', 'at', 'appVersion', 'sentiment', 'labels']

# Project Directory Anchors
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
COMPONENTS_DIR = SRC_DIR / "components"
FRONTEND_DIR = SRC_DIR / "frontend"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = Path(os.getenv("DATA_DIR", "").strip() or (PROJECT_ROOT / "data"))

# One-time sys.path bootstrapping for hermetic module execution
import sys
for _p in (PROJECT_ROOT, SRC_DIR, COMPONENTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
