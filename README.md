# Play Store Review Analyzer 📱

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-playstore--review--analyzer-blue?logo=docker)](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-Automated%20Suite-brightgreen)](tests/)

An end-to-end user feedback intelligence platform and REST API for scraping, categorizing, and synthesizing reviews from the Google Play Store. Powered by fine-tuned Deep Learning (RoBERTa), Ensemble Machine Learning (Random Forest + XGBoost), and local LLM reasoning (Ollama).

Runs in a single lightweight Docker container connecting directly to your host machine's Ollama instance via `host.docker.internal`.

---

## 1. Project Overview & Capabilities

Play Store Review Analyzer helps developers, product managers, and QA teams turn high volumes of user feedback into categorized, actionable engineering priorities.

### Core Capabilities

- **Live Review Scraping**: Fetches live reviews on-demand for any Google Play Store application package using `google-play-scraper`, with configurable sorting (*Most Relevant*, *Newest*) and review volume (10–500).
- **Binary Sentiment Classification**: Employs a fine-tuned **RoBERTa** (`FacebookAI/roberta-base`) PyTorch model with INT8 dynamic quantization for high-throughput, low-latency CPU inference classifying reviews into *Positive* and *Negative*.
- **Multi-Label Aspect Categorization**: Extracts TF-IDF linguistic features and runs an ensemble voting classifier (**Random Forest + XGBoost**) to automatically tag feedback with key operational categories: *Bugs*, *UI/UX*, *Login Problems*, *Performance*, and *Features*.
- **Local AI Engineering Recommendations**: Clusters negative reviews by category and prompts your host machine's **Ollama** LLM (**Qwen 3.5**, **LLaMA 3.2**, **Mistral**, etc.) via `host.docker.internal` to generate concrete, prioritized fixes.
- **Glassmorphic Analytics Dashboard**: A responsive single-page web interface built with vanilla HTML5, CSS3, JavaScript (ES6+), and **Chart.js**—featuring live KPI cards, interactive sentiment and aspect distribution charts, and a filterable, paginated review explorer.
- **High-Performance FastAPI Backend**: Complete with native GZip response compression (75–85% payload reduction), in-memory query caching for repeat requests, startup model pre-warming, and interactive OpenAPI documentation (`/docs`).

---

## 2. Project Structure & Navigation

The repository is organized into modular backend, frontend, model, script, and container directories:

```text
playstore-review-analyzer/
├── src/                          # Main application source directory
│   ├── components/               # Core modular backend components
│   │   ├── api.py                # FastAPI REST API, GZip middleware & static mounting
│   │   ├── app.py                # Server launcher script
│   │   ├── config.py             # Centralized configuration & environment resolution
│   │   ├── models.py             # RoBERTa INT8 loader, tokenizer & ensemble predictor
│   │   ├── pipeline.py           # Orchestrator (Scrape -> Clean -> Classify -> Suggest)
│   │   ├── preprocessing.py      # Pre-compiled regex cleaning & English filtering
│   │   ├── scraper.py            # Review scraping via google-play-scraper
│   │   ├── storage.py            # Atomic JSON persistence & structured review exports
│   │   └── suggestions.py        # Review grouping & Ollama client integration
│   ├── dataset/                  # Labeled review datasets
│   │   └── gpreviews_2.csv       # Multi-aspect labeled training dataset
│   ├── frontend/                 # Web UI single-page dashboard
│   │   ├── index.html            # Responsive glassmorphism dashboard
│   │   ├── styles.css            # CSS design system & animations
│   │   ├── app.js                # Client analytics, state & Chart.js charts
│   │   ├── server.js             # Optional standalone Node.js proxy server (port 3000)
│   │   ├── favicon.svg           # Application icon
│   │   └── package.json          # Frontend npm scripts
│   ├── __init__.py               # Package initializer & public API exports
│   ├── api.py                    # Re-export entrypoint for src.components.api
│   ├── app.py                    # Re-export entrypoint for src.components.app
│   ├── config.py                 # Re-export entrypoint for src.components.config
│   ├── models.py                 # Re-export entrypoint for src.components.models
│   ├── pipeline.py               # Re-export entrypoint for src.components.pipeline
│   ├── preprocessing.py          # Re-export entrypoint for src.components.preprocessing
│   ├── scraper.py                # Re-export entrypoint for src.components.scraper
│   ├── storage.py                # Re-export entrypoint for src.components.storage
│   └── suggestions.py            # Re-export entrypoint for src.components.suggestions
├── models/                       # Model artifacts directory (weights gitignored via .gitkeep)
│   ├── ensemble_models/          # Ensemble classifier, MultiLabelBinarizer, TF-IDF
│   └── sentiment_model/          # Fine-tuned RoBERTa PyTorch weights
├── notebooks/                    # Research, prototyping, and training workflows
├── review/                       # Presentation & study deliverables
├── docs/                         # Extended project specifications
│   └── project_structure.md      # Detailed architectural & component documentation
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
│   ├── test_storage.py           # Atomic JSON persistence & path sanitization tests
│   └── test_suggestions.py       # Review grouping & Ollama prompting tests
├── .github/workflows/            # CI/CD automation
│   ├── ci.yml                    # Automated unittest matrix (Python 3.10, 3.11, 3.12)
│   └── docker-publish.yml        # Docker Hub container build & push workflow
├── Dockerfile                    # Multi-stage production container definition
├── .dockerignore                 # Container build exclusion rules
├── .env.example                  # Environment variable template
├── .gitignore                    # Git ignore specifications
├── LICENSE                       # Apache 2.0 license
├── README.md                     # Project documentation
└── requirements.txt              # Production Python dependencies
```

For a detailed file-by-file component breakdown, refer to [docs/project_structure.md](docs/project_structure.md).

---

## 3. Prerequisites

To run the platform locally, you only need **Docker** and **Ollama** installed on your host machine:

### Software Requirements

1. **Docker**: [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows / macOS) or Docker Engine (Linux).
2. **Ollama**: Installed natively on your host machine from [ollama.ai](https://ollama.ai).

### System Requirements

| Requirement | Minimum | Recommended | Notes |
| :--- | :--- | :--- | :--- |
| **Operating System** | Windows 10/11, macOS, or Linux | Windows 11 / Ubuntu 22.04+ / macOS 13+ | Cross-platform container support |
| **RAM** | `4 GB` | `8 GB+` | Supports running both web container and host Ollama model |
| **Disk Space** | `2 GB` | `4 GB+` | Holds Docker container image and host LLM weights |

---

## 4. Local Setup Guide

The application runs as a single pre-built Docker container that connects directly to the Ollama instance running on your host machine via `host.docker.internal`.

### Step 1: Start Ollama on Host

By default, Ollama only listens on `127.0.0.1`. To allow the Docker container to communicate with it, ensure Ollama is listening on all interfaces (`0.0.0.0`):

**Windows PowerShell:**
```powershell
$env:OLLAMA_HOST="0.0.0.0:11434"
ollama serve
```

**Linux / macOS:**
```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

*(Optional: Pull the default lightweight model in a separate terminal: `ollama pull qwen3.5:0.8b`)*

---

### Step 2: Run the Docker Container

Run the pre-built image from Docker Hub with a persistent named volume to store scraped reviews:

```bash
docker run -d \
  --name playstore-analyzer \
  -p 8000:8000 \
  -v playstore_reviews_data:/app/data \
  --add-host=host.docker.internal:host-gateway \
  subhasishsaha/playstore-review-analyzer:latest
```

> **Note on `--add-host`**: The `--add-host=host.docker.internal:host-gateway` flag ensures that `host.docker.internal` resolves correctly across Linux, Windows, and macOS. Inside the container, `OLLAMA_BASE_URL` is automatically pre-configured to `http://host.docker.internal:11434`.

---

### Step 3: Review Persistence & Storage

Every searched app automatically persists its user reviews—along with **model-generated sentiment**, **aspect tags**, and **AI recommendations**—to a single structured JSON file in the `data/` directory:

```text
data/
└── <app_id>/
    └── <timestamp>_<reviewcount>_<reviewtype>.json
```

- **Example**: `data/com.whatsapp/20261129_224500_100_most_relevant.json`
- **Naming Convention**: `{timestamp}_{reviewcount}_{reviewtype}.json` where `reviewtype` is `most_relevant` or `newest`.
- **JSON Structure**:
  ```json
  {
    "app_id": "com.whatsapp",
    "timestamp": "2026-11-29T22:45:00",
    "review_count": 100,
    "sort_order": "most_relevant",
    "reviews": [
      {
        "reviewId": "...",
        "userName": "...",
        "content": "...",
        "score": 1,
        "at": "2026-11-20T10:00:00",
        "appVersion": "2.24.1",
        "sentiment": "Negative",
        "tags": "Bugs, Login Problems",
        "labels": ["Bugs", "Login Problems"]
      }
    ],
    "ai-suggestions": "### Suggestions for: Bugs\n1. Resolve crash on authentication..."
  }
  ```
- **Single Consolidated File**: Eliminates maintaining separate CSV and Markdown files; reviews and AI action items are unified in one clean JSON structure.
- **Persistent Volume**: Using `-v playstore_reviews_data:/app/data` ensures reviews persist across container restarts, removals, and upgrades.
- **Host Folder Mount (Alternative)**: To store data files directly on your local host drive:
  - **Linux / macOS**: `-v $(pwd)/data:/app/data`
  - **Windows PowerShell**: `-v ${PWD}\data:/app/data`

---

### Step 4: Access the Application

- **Web Dashboard**: Open [`http://localhost:8000`](http://localhost:8000) in your browser.
- **Interactive API Documentation**: Open [`http://localhost:8000/docs`](http://localhost:8000/docs) for Swagger/OpenAPI docs.

---

### Managing the Container

```bash
# View live application logs
docker logs -f playstore-analyzer

# Stop the container
docker stop playstore-analyzer

# Restart the container
docker start playstore-analyzer

# Remove the container
docker rm -f playstore-analyzer
```

---

### Optional: Configuration & Environment Variables

You can customize port, model, or scraper parameters by passing `-e` flags to `docker run`:

```bash
docker run -d \
  --name playstore-analyzer \
  -p 8000:8000 \
  --add-host=host.docker.internal:host-gateway \
  -e OLLAMA_MODEL="llama3.2" \
  -e DEFAULT_REVIEW_COUNT=150 \
  subhasishsaha/playstore-review-analyzer:latest
```

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `PORT` | `8000` | Port for the FastAPI server inside the container |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Address to connect to your host machine's Ollama instance |
| `OLLAMA_MODEL` | `qwen3.5:0.8b` | Ollama LLM to use for synthesizing developer action items |
| `DEFAULT_REVIEW_COUNT` | `100` | Default review count fetched per query (10–500) |
| `DEFAULT_LANG` | `en` | Default review language filter |
| `DEFAULT_COUNTRY` | `us` | Default Google Play Store country store code |
| `DATA_DIR` | `/app/data` | Directory for persisting structured JSON review logs |
| `ROBERTA_MODEL_PATH` | `roberta-base` | Custom path or identifier for RoBERTa sentiment classifier |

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
