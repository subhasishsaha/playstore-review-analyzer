# Play Store Review Analyzer 📱

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-playstore--review--analyzer-blue?logo=docker)](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg)](docker-compose.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-Automated%20Suite-brightgreen)](tests/)

An end-to-end user feedback intelligence platform and REST API for scraping, categorizing, and synthesizing reviews from the Google Play Store. Powered by fine-tuned Deep Learning (RoBERTa), Ensemble Machine Learning (Random Forest + XGBoost), and local LLM reasoning (Ollama).

Designed to run locally with zero host pollution using **Docker Compose**.

---

## 1. Project Overview & Capabilities

Play Store Review Analyzer helps developers, product managers, and QA teams turn high volumes of user feedback into categorized, actionable engineering priorities.

### Core Capabilities

- **Live Review Scraping**: Fetches live reviews on-demand for any Google Play Store application package using `google-play-scraper`, with configurable sorting (*Most Relevant*, *Newest*) and review volume (10–500).
- **Binary Sentiment Classification**: Employs a fine-tuned **RoBERTa** (`FacebookAI/roberta-base`) PyTorch model with INT8 dynamic quantization for high-throughput, low-latency CPU inference classifying reviews into *Positive* and *Negative*.
- **Multi-Label Aspect Categorization**: Extracts TF-IDF linguistic features and runs an ensemble voting classifier (**Random Forest + XGBoost**) to automatically tag feedback with key operational categories: *Bugs*, *UI/UX*, *Login Problems*, *Performance*, and *Features*.
- **Local AI Engineering Recommendations**: Clusters negative reviews by category and prompts a local LLM via **Ollama** (**Qwen 3.5**, **LLaMA 3.2**, **Mistral**, etc.) to generate concrete, prioritized fixes. Missing models are automatically pulled on-demand.
- **Glassmorphic Analytics Dashboard**: A responsive single-page web interface built with vanilla HTML5, CSS3, JavaScript (ES6+), and **Chart.js**—featuring live KPI cards, interactive sentiment and aspect distribution charts, and a filterable, paginated review explorer.
- **High-Performance FastAPI Backend**: Complete with native GZip response compression (75–85% payload reduction), in-memory query caching for repeat requests, startup model pre-warming, and interactive OpenAPI documentation (`/docs`).

---

## 2. Project Structure & Navigation

The repository is modularized into distinct backend, frontend, model, script, and container directories:

```text
playstore-review-analyzer/
├── frontend/                     # Web UI dashboard
│   ├── index.html                # Responsive glassmorphism dashboard
│   ├── styles.css                # CSS design system & animations
│   ├── app.js                    # Client analytics, state & Chart.js charts
│   ├── server.js                 # Optional standalone Node.js proxy server (port 3000)
│   ├── favicon.svg               # Application icon
│   └── package.json              # Frontend npm scripts
├── src/                          # Core Python backend & ML pipeline
│   ├── api.py                    # FastAPI REST API, GZip middleware & static mounting
│   ├── app.py                    # Server launcher script
│   ├── config.py                 # Centralized configuration & environment resolution
│   ├── models.py                 # RoBERTa INT8 loader, tokenizer & ensemble predictor
│   ├── pipeline.py               # Orchestrator (Scrape -> Clean -> Classify -> Suggest)
│   ├── preprocessing.py          # Pre-compiled regex cleaning & English filtering
│   ├── scraper.py                # Review scraping via google-play-scraper
│   └── suggestions.py            # Review grouping & Ollama client integration
├── Models/                       # Model artifacts directory (weights gitignored via .gitkeep)
│   ├── ensemble_models/          # Ensemble classifier, MultiLabelBinarizer, TF-IDF
│   └── sentiment_model/          # Fine-tuned RoBERTa PyTorch weights
├── docs/                         # Extended project specifications
│   └── PROJECT_STRUCTURE.md      # Detailed architectural & component documentation
├── scripts/                      # Operational & maintenance utilities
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
├── .github/workflows/            # CI/CD automation
│   ├── ci.yml                    # Automated unittest matrix (Python 3.10, 3.11, 3.12)
│   └── docker-publish.yml        # Docker Hub container build & push workflow
├── docker-compose.yml            # Multi-service stack (FastAPI + Ollama with auto-pull)
├── Dockerfile                    # Multi-stage production container definition
├── .dockerignore                 # Container build exclusion rules
├── .env.example                  # Environment variable template
├── .gitignore                    # Git ignore specifications
├── LICENSE                       # Apache 2.0 license
├── README.md                     # Project documentation
└── requirements.txt              # Production Python dependencies
```

For a detailed file-by-file component breakdown, refer to [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md).

---

## 3. Prerequisites

To run the application locally, **Docker and Docker Compose** are the only required software. You do not need to install Python, Ollama, or Node.js on your host machine.

### System Requirements

| Requirement | Minimum | Recommended | Notes |
| :--- | :--- | :--- | :--- |
| **Operating System** | Windows 10/11, macOS, or Linux | Windows 11 / Ubuntu 22.04+ / macOS 13+ | Cross-platform container support |
| **Docker Engine** | 20.10+ | 24.0+ | [Docker Desktop](https://www.docker.com/products/docker-desktop/) or Docker Engine |
| **Docker Compose** | 2.0+ (v2) | 2.20+ | Included with Docker Desktop |
| **RAM** | `4 GB` | `8 GB+` | Supports running both web app and local LLM |
| **Disk Space** | `4 GB` | `6 GB+` | Holds Docker images and cached Ollama model weights |

---

## 4. Local Setup Guide

The application is deployed using **Docker Compose**, which orchestrates two cooperative services on an isolated internal network:

1. **`ollama`**: Runs the official Ollama daemon (`ollama/ollama:latest`) from Docker Hub, automatically pulling and caching the configured LLM (`qwen3.5:0.8b` by default) into persistent volume storage (`playstore_ollama_models`) on startup.
2. **`web`**: Runs the Play Store Review Analyzer application (`subhasishsaha/playstore-review-analyzer:latest`), exposing the dashboard and REST API once the Ollama service is healthy.

### Quick Start

You can run the entire platform by cloning the repository or simply downloading `docker-compose.yml`:

#### Option A: Clone the Repository
```bash
git clone https://github.com/subhasishsaha/playstore-review-analyzer.git
cd playstore-review-analyzer
docker compose up -d
```

#### Option B: Standalone (Using only `docker-compose.yml`)
```bash
# Linux / macOS:
curl -O https://raw.githubusercontent.com/subhasishsaha/playstore-review-analyzer/main/docker-compose.yml

# Windows PowerShell:
curl.exe -O https://raw.githubusercontent.com/subhasishsaha/playstore-review-analyzer/main/docker-compose.yml
# (or: Invoke-WebRequest -Uri https://raw.githubusercontent.com/subhasishsaha/playstore-review-analyzer/main/docker-compose.yml -OutFile docker-compose.yml)

# Launch the full stack
docker compose up -d
```

Follow startup and model initialization progress:
```bash
docker compose logs -f
```

### Accessing the Application

- **Dashboard**: Open [`http://localhost:8000`](http://localhost:8000) in your web browser.
- **Interactive API Documentation**: Open [`http://localhost:8000/docs`](http://localhost:8000/docs) for Swagger/OpenAPI docs.
- **Ollama API**: Accessible directly on [`http://localhost:11434`](http://localhost:11434).

### Managing the Stack

```bash
# View service status and healthchecks
docker compose ps

# View live application logs
docker compose logs -f web

# Stop all services (preserves downloaded LLM weights in volume)
docker compose down

# Stop all services and delete persistent model volume (clean reset)
docker compose down -v
```

### Configuration & Environment Variables

You can customize runtime behavior by creating a `.env` file in the project root:

```bash
# Copy example configuration template
cp .env.example .env
```

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `PORT` | `8000` | Host port mapped to the web dashboard and API |
| `OLLAMA_MODEL` | `qwen3.5:0.8b` | Ollama LLM pulled and used for action items |
| `OLLAMA_BASE_URL` | `http://ollama:11434` | Internal URL for Ollama daemon communication |
| `DEFAULT_REVIEW_COUNT` | `100` | Default review count fetched per query (10–500) |
| `DEFAULT_LANG` | `en` | Default review language filter |
| `DEFAULT_COUNTRY` | `us` | Default Google Play Store country store code |
| `APP_IMAGE` | `subhasishsaha/playstore-review-analyzer:latest` | Pre-built application image pulled from Docker Hub |

Production images are automatically built from the `Dockerfile` via GitHub Actions and published to Docker Hub (`subhasishsaha/playstore-review-analyzer:latest`). Users do not need to build anything locally.

*(Developers modifying source files locally can rebuild the image at any time with `docker build -t subhasishsaha/playstore-review-analyzer:latest .`)*

---

## 5. Testing & Verification

For developers and contributors running or extending unit tests, the test suite can be run within a standard Python virtual environment:

### Setting Up Development Test Environment

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate   # Windows PowerShell / CMD
# source .venv/bin/activate  # Linux / macOS

# 2. Install test dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Running the Test Suite

```bash
# Run the complete automated test discovery suite
python -m unittest discover -s tests
```

### Running Specific Test Modules

```bash
# 1. Configuration & environment variable resolution tests
python -m unittest tests/test_config.py

# 2. Text preprocessing, regex sanitization & language filter tests
python -m unittest tests/test_preprocessing.py

# 3. Review clustering & Ollama client prompting tests
python -m unittest tests/test_suggestions.py

# 4. Pipeline orchestration & JSON serialization tests
python -m unittest tests/test_pipeline.py

# 5. FastAPI REST API endpoints & static routing tests
python -m unittest tests/test_api.py

# 6. Model artifact resolution & classifier alignment tests
python -m unittest tests/test_models.py
```

### Test Suite Coverage Breakdown

- **`tests/test_config.py`**: Validates default scraping parameters, sorting options, model filename extensions, and Ollama connection configurations.
- **`tests/test_preprocessing.py`**: Verifies URL stripping, HTML entity cleaning, emoji conversion, null-value resilience, whole-text English detection, and sentence-level fallback filtering.
- **`tests/test_suggestions.py`**: Tests negative review clustering, model tag normalization, timeout configurations, and removal of reasoning model `<think>` tags.
- **`tests/test_pipeline.py`**: Tests `_sanitize_for_json` across timestamps, NumPy arrays, NaNs, and nested structures; validates query parameter ranges.
- **`tests/test_api.py`**: Tests `/api/health`, `/api/models`, `/api/analyze` request validation, HTTP error codes, CORS headers, and dashboard file delivery.
- **`tests/test_models.py`**: Verifies path resolution logic across local and remote repositories, input validation, and sentiment label alignment.

---

## 📄 License

This project is licensed under the Apache 2.0 License. See the [LICENSE](LICENSE) file for complete details.
