# Play Store Review Analyzer 📱

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg)](docker-compose.yml)
[![Tests](https://img.shields.io/badge/Tests-Automated%20Suite-brightgreen)](tests/)

An end-to-end feedback analysis platform and REST API for scraping, categorizing, and synthesizing user feedback from the Google Play Store. Powered by fine-tuned Deep Learning (RoBERTa), Ensemble Machine Learning (Random Forest + XGBoost), and local LLM reasoning (Ollama).

---

## 1. Project Overview & Capabilities

Play Store Review Analyzer helps developers, product managers, and QA teams turn overwhelming volumes of app reviews into prioritized, actionable engineering tasks.

### Core Capabilities

- **Automated Review Scraping**: Fetches live reviews on-demand for any valid Google Play Store app package using `google-play-scraper` with customizable sorting (*Most Relevant*, *Newest*) and review volume (10–500).
- **Binary Sentiment Classification**: Employs a fine-tuned **RoBERTa** (`FacebookAI/roberta-base`) PyTorch model with INT8 dynamic quantization for high-throughput, low-latency CPU inference classifying reviews into *Positive* and *Negative*.
- **Multi-Label Aspect Categorization**: Extracts TF-IDF linguistic features and runs an ensemble voting classifier (**Random Forest + XGBoost**) to automatically tag feedback with key operational categories: *Bugs*, *UI/UX*, *Login Problems*, *Performance*, and *Features*.
- **Local AI Engineering Recommendations**: Clusters negative reviews by category and prompts a local LLM via **Ollama** (**Qwen 3.5**, **LLaMA 3.2**, **Mistral**, etc.) to generate concrete, high-impact fixes. If a requested model is missing locally, the backend automatically pulls it on-demand.
- **Glassmorphic Analytics Dashboard**: A responsive single-page web interface built with vanilla HTML5, CSS3, JavaScript (ES6+), and **Chart.js**—featuring live KPI cards, interactive sentiment and aspect distribution charts, and a filterable, paginated review explorer.
- **High-Performance FastAPI Backend**: Complete with native GZip response compression (75–85% payload reduction), in-memory LRU/TTL caching for repeat queries (<10ms response), startup model pre-warming, and OpenAPI/Swagger documentation (`/docs`).

---

## 2. Project Structure & Navigation

The repository is modularized into distinct backend, frontend, model, script, and documentation directories:

```text
playstore-review-analyzer/
├── frontend/                     # Python-independent Web UI
│   ├── index.html                # Responsive glassmorphism dashboard
│   ├── styles.css                # Modern CSS design system & animations
│   ├── app.js                    # Client-side analytics, state & Chart.js charts
│   ├── server.js                 # Optional Node.js proxy server (port 3000)
│   ├── favicon.svg               # Application icon
│   └── package.json              # Frontend npm scripts (`npm start`)
├── src/                          # Core Python backend & ML pipeline
│   ├── api.py                    # FastAPI REST API, GZip middleware & static mounting
│   ├── app.py                    # Server launcher script (`python src/app.py`)
│   ├── config.py                 # Centralized configuration & environment resolution
│   ├── models.py                 # RoBERTa INT8 loader, tokenizer & ensemble predictor
│   ├── pipeline.py               # Orchestrator (Scrape -> Clean -> Classify -> Suggest)
│   ├── preprocessing.py          # Pre-compiled regex cleaning & English filtering
│   ├── scraper.py                # Review scraping via google_play_scraper
│   └── suggestions.py            # Review grouping & Ollama client integration
├── Models/                       # Model artifacts directory (weights gitignored via .gitkeep)
│   ├── ensemble_models/          # Trained ensemble classifier, MultiLabelBinarizer, TF-IDF
│   └── sentiment_model/          # Fine-tuned RoBERTa PyTorch weights (best_model_state.bin)
├── scripts/                      # Operational & maintenance utilities
│   ├── README.md                 # Scripts documentation & execution guide
│   ├── score.py                  # Azure Machine Learning scoring endpoint script
│   ├── update_local_model.py     # Base RoBERTa model/tokenizer caching utility
│   └── upload_model_to_hf.py     # Hugging Face Hub upload automation
├── tests/                        # Automated unit and integration test suite
│   ├── test_api.py               # FastAPI endpoint & static asset tests
│   ├── test_config.py            # Environment & default configuration tests
│   ├── test_models.py            # Resource resolution & prediction alignment tests
│   ├── test_pipeline.py          # Data sanitization & pipeline orchestration tests
│   ├── test_preprocessing.py     # Text cleaning & language detection tests
│   └── test_suggestions.py       # Review grouping & Ollama prompting tests
├── docs/                         # Extended project specifications
│   └── PROJECT_STRUCTURE.md      # Detailed architectural & component documentation
├── .github/workflows/            # CI/CD automation
│   ├── ci.yml                    # Automated unittest matrix (Python 3.10, 3.11, 3.12)
│   └── docker-publish.yml        # Docker Hub automated container build & push
├── .repo-push/                   # Repo-push publication configuration
│   ├── config.yaml               # Target remotes & exclusions config
│   └── actions.yaml              # Declarative CI/CD action recipes
├── Dataset/                      # Benchmark dataset (gpreviews_2.csv)
├── Notebooks/                    # Exploratory & model training Jupyter notebooks
├── Review/                       # Conference paper, slides & academic deliverables
├── Dockerfile                    # Multi-stage production container definition
├── docker-compose.yml            # Multi-service stack (FastAPI + Ollama + Model Puller)
├── .dockerignore                 # Container build exclusion rules
├── .env.example                  # Environment variable template
├── .gitignore                    # Git ignore specifications
├── LICENSE                       # Apache 2.0 license
├── README.md                     # Project documentation
└── requirements.txt              # Production Python dependencies
```

For a comprehensive file-by-file breakdown, refer to [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md).

---

## 3. Prerequisites

Before running the project locally, ensure your environment meets the following requirements:

### System & Runtime Requirements

| Dependency | Minimum Version | Recommended | Notes |
| :--- | :--- | :--- | :--- |
| **Operating System** | Windows 10/11, macOS, or Linux | Windows 11 / Ubuntu 22.04+ | Cross-platform compatibility |
| **Python** | `3.10` | `3.10` – `3.12` | Required for native virtual environment |
| **RAM** | `4 GB` | `8 GB+` | Needed to load models and local LLM simultaneously |
| **Disk Space** | `3 GB` | `5 GB+` | Holds Python dependencies, model weights, and LLM |

### Service Dependencies

1. **Ollama** *(Required for AI suggestions)*:
   - Download and install Ollama from [ollama.ai](https://ollama.ai).
   - Ensure the Ollama daemon is running (`ollama serve`).
   - Default model: `qwen3.5:0.8b` (can be pulled via `ollama pull qwen3.5:0.8b`, or pulled automatically by the backend on first query).
2. **Docker & Docker Compose** *(Optional, for containerized setup)*:
   - [Docker Desktop](https://www.docker.com/products/docker-desktop/) on Windows/macOS, or Docker Engine + Compose plugin on Linux.
3. **Node.js 18+** *(Optional)*:
   - Only needed if you plan to run the standalone frontend proxy server in `frontend/`.

---

## 4. Local Setup Guide

Choose either **Docker Compose** (recommended, zero host pollution) or a **Native Python Virtual Environment**.

### Method A: Docker Compose Setup (Recommended)

Docker Compose starts the FastAPI application, the official Ollama daemon, and an automated model pre-puller on a shared internal bridge network with persistent volume caching:

```bash
# 1. Clone the repository
git clone https://github.com/subhasishsaha/playstore-review-analyzer.git
cd playstore-review-analyzer

# 2. Start the full stack in detached mode
docker compose up -d

# 3. View startup, model pulling, and server logs
docker compose logs -f
```

- **Dashboard**: Access the web UI at [`http://localhost:8000`](http://localhost:8000).
- **Interactive API Docs**: View Swagger/OpenAPI docs at [`http://localhost:8000/docs`](http://localhost:8000/docs).
- **Model Persistence**: LLM weights are saved to the `playstore_ollama_models` Docker volume and persist across container rebuilds.

To stop the containers:
```bash
docker compose down
```

---

### Method B: Native Python Setup

#### Step 1: Clone the Repository
```bash
git clone https://github.com/subhasishsaha/playstore-review-analyzer.git
cd playstore-review-analyzer
```

#### Step 2: Create and Activate a Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate on Windows (Command Prompt / PowerShell):
.\.venv\Scripts\activate

# Activate on Linux / macOS:
source .venv/bin/activate
```

#### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### Step 4: Start the Local Ollama Daemon
In a separate terminal, launch Ollama and pull the default lightweight model:
```bash
ollama serve
ollama pull qwen3.5:0.8b
```

#### Step 5: (Optional) Configure Environment Variables
Copy the template configuration file if you wish to customize port, host, or model settings:
```bash
# Windows:
copy .env.example .env

# Linux / macOS:
cp .env.example .env
```

#### Step 6: Launch the Application
```bash
python src/app.py
```
*(Alternatively, run directly via Uvicorn: `uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload`)*

- Open [`http://localhost:8000`](http://localhost:8000) in your browser.
- Open [`http://localhost:8000/docs`](http://localhost:8000/docs) for the OpenAPI interactive explorer.

---

### Optional: Standalone Frontend Proxy Server

If developing UI features independently, run the Node.js server inside `frontend/`:
```bash
cd frontend
npm start
```
The Node.js server runs at `http://localhost:3000` and automatically proxies all `/api/*` network calls to FastAPI on port 8000.

---

### Configuration Reference

All application settings can be configured via environment variables or a root `.env` file:

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `HOST` | `127.0.0.1` | Network interface for FastAPI server |
| `PORT` | `8000` | Port for FastAPI server |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server API URL (`http://ollama:11434` in Docker) |
| `OLLAMA_MODEL` | `qwen3.5:0.8b` | Default LLM model for suggestion synthesis |
| `DEFAULT_REVIEW_COUNT` | `100` | Default review count fetched per query (10 – 500) |
| `DEFAULT_LANG` | `en` | Review language filter |
| `DEFAULT_COUNTRY` | `us` | Google Play Store country store code |

---

## 5. Testing & Verification

The project includes an automated test suite covering API routing, ML models, preprocessing logic, Ollama integration, and configuration validation.

### Running the Full Test Suite

With your virtual environment activated:
```bash
python -m unittest discover -s tests
```

### Running Specific Test Modules

```bash
# 1. API endpoint & static asset routing tests
python -m unittest tests/test_api.py

# 2. Text preprocessing & language filtering tests
python -m unittest tests/test_preprocessing.py

# 3. Ollama prompting & review grouping tests
python -m unittest tests/test_suggestions.py

# 4. End-to-end pipeline & JSON sanitization tests
python -m unittest tests/test_pipeline.py

# 5. Configuration & constants validation tests
python -m unittest tests/test_config.py

# 6. Model path resolution & predictions tests
python -m unittest tests/test_models.py
```

### Test Suite Coverage Breakdown

- **`tests/test_api.py`**: Verifies `/api/health`, `/api/models`, `/api/analyze` request validation, HTTP 400/422/500 error handling, CORS headers, favicon serving, and root dashboard delivery.
- **`tests/test_models.py`**: Validates artifact paths in `Models/`, empty and mixed input handling, label output structures, and sentiment class alignment.
- **`tests/test_preprocessing.py`**: Tests URL stripping, HTML removal, emoji sanitation, non-string edge cases, whole-text English fast-path, and sentence-level fallback filtering.
- **`tests/test_pipeline.py`**: Validates `_sanitize_for_json` across dates, NumPy arrays, NaN values, Pandas timestamps, and nested dictionaries; validates `analyze_reviews_data` input constraints.
- **`tests/test_suggestions.py`**: Validates negative review aggregation, model name normalization, Ollama client timeouts, reasoning model `<think>` tag stripping, and model availability checks.
- **`tests/test_config.py`**: Tests sort mappings, default review limits, Hugging Face artifact filenames, and Ollama configuration defaults.

---

## 📄 License

This project is licensed under the Apache 2.0 License. See the [LICENSE](LICENSE) file for complete details.
