# Play Store Review Analyzer

[![Docker Pulls](https://img.shields.io/docker/pulls/subhasishsaha/playstore-review-analyzer?color=blue&logo=docker)](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
[![Docker Image Size](https://img.shields.io/docker/image-size/subhasishsaha/playstore-review-analyzer/latest?color=green&logo=docker)](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
[![GitHub Repository](https://img.shields.io/badge/GitHub-subhasishsaha%2Fplaystore--review--analyzer-blue?logo=github)](https://github.com/subhasishsaha/playstore-review-analyzer)
[![FastAPI](https://img.shields.io/badge/FastAPI-v2.0.0-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Play Store Review Analyzer** is an end-to-end NLP analytics platform and web dashboard designed for mobile developers, QA engineers, and product teams. It scrapes real-time user feedback from Google Play, classifies sentiment with INT8-quantized RoBERTa, categorizes complaints into aspect tags with an ensemble model (Random Forest + XGBoost), and synthesizes prioritized engineering action items using your local Ollama LLM.

---

## ⚡ Key Highlights & Architecture

- **Zero Ollama Bloat**: Ollama runs natively on your host machine. The container connects directly to host Ollama via `host.docker.internal:11434`, eliminating 5+ GB of duplicated container layers and GPU pass-through friction.
- **RoBERTa INT8 Dynamic CPU Quantization**: Optimized PyTorch model achieves sub-second inference on standard CPUs without GPU requirements.
- **Ensemble Multi-Label Categorization**: TF-IDF + Random Forest + XGBoost voting classifier tags reviews into actionable categories: *Bugs*, *UI/UX*, *Login Problems*, *Performance*, and *Features*.
- **Single-File Structured Persistence**: Persists scraped feedback, sentiment, tags, and AI recommendations into a unified, versioned JSON file (`data/<app_id>/<timestamp>_<count>_<type>.json`).
- **Interactive Glassmorphic Dashboard**: Clean single-page application built with vanilla JavaScript, Chart.js, and CSS glassmorphism.
- **Hardened Security**: Runs as an unprivileged non-root user (`appuser`, UID 1000) with container health checks and directory traversal defense.

---

## 🚀 Quick Start

### 1. Ensure Host Ollama is Running

Make sure Ollama is installed and running on your host machine with your model of choice:

```bash
# Pull and start your preferred model (default: qwen3.5:0.8b)
ollama run qwen3.5:0.8b
```

### 2. Run the Container

```bash
docker run -d \
  --name playstore-analyzer \
  -p 8000:8000 \
  --add-host=host.docker.internal:host-gateway \
  -v playstore_reviews_data:/app/data \
  subhasishsaha/playstore-review-analyzer:latest
```

> **Why `--add-host=host.docker.internal:host-gateway`?**  
> This flag allows the Docker container to seamlessly communicate with the Ollama instance running on your host machine at `http://host.docker.internal:11434` across Linux, macOS, and Windows.

---

## 🌐 Accessing the Application

- **Web Dashboard**: [`http://localhost:8000`](http://localhost:8000)
- **Interactive OpenAPI Documentation**: [`http://localhost:8000/docs`](http://localhost:8000/docs)
- **Health Check Endpoint**: [`http://localhost:8000/api/health`](http://localhost:8000/api/health)

---

## 💾 Review Persistence & Storage

Persisted review data is saved directly to `/app/data` inside the container. By attaching the named volume `playstore_reviews_data`, your data survives container updates and removals:

```text
/app/data/
└── <app_id>/
    └── <timestamp>_<reviewcount>_<reviewtype>.json
```

**Output JSON Structure**:
```json
{
  "app_id": "com.spotify.music",
  "timestamp": "2026-11-30T02:00:00",
  "review_count": 100,
  "sort_order": "most_relevant",
  "reviews": [
    {
      "reviewId": "gp:AOqp...",
      "userName": "Alex",
      "content": "Playback freezes when switching to bluetooth.",
      "score": 1,
      "at": "2026-11-20T10:00:00",
      "appVersion": "8.9.10",
      "sentiment": "Negative",
      "tags": "Bugs, Performance",
      "labels": ["Bugs", "Performance"]
    }
  ],
  "ai-suggestions": "### Suggestions for: Bugs\n1. Resolve audio session release on bluetooth disconnect..."
}
```

### Host Mount Alternative
To save JSON files directly into a directory on your host filesystem:

- **Linux / macOS**: `-v $(pwd)/data:/app/data`
- **Windows PowerShell**: `-v ${PWD}\data:/app/data`

---

## ⚙️ Environment Variables

Customize container configuration using `-e` flags:

```bash
docker run -d \
  --name playstore-analyzer \
  -p 8000:8000 \
  --add-host=host.docker.internal:host-gateway \
  -e OLLAMA_MODEL="llama3.2" \
  -e DEFAULT_REVIEW_COUNT=150 \
  -v playstore_reviews_data:/app/data \
  subhasishsaha/playstore-review-analyzer:latest
```

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `PORT` | `8000` | Port for the FastAPI server inside the container |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | URL to reach host Ollama |
| `OLLAMA_MODEL` | `qwen3.5:0.8b` | Ollama LLM to use for synthesizing developer action items |
| `DEFAULT_REVIEW_COUNT` | `100` | Default number of reviews to fetch (10–500) |
| `DEFAULT_LANG` | `en` | Review language filter code |
| `DEFAULT_COUNTRY` | `us` | Google Play Store country code |
| `DATA_DIR` | `/app/data` | Directory for storing persistent JSON review logs |
| `ROBERTA_MODEL_PATH` | `roberta-base` | Custom local path or identifier for RoBERTa sentiment classifier |

---

## 🛠️ Container Operations

```bash
# View live container logs
docker logs -f playstore-analyzer

# Stop the container
docker stop playstore-analyzer

# Start a stopped container
docker start playstore-analyzer

# Inspect persisted files inside volume
docker run --rm -v playstore_reviews_data:/data alpine ls -la /data

# Remove container
docker rm -f playstore-analyzer
```

---

## 🔗 Links & Resources

- **GitHub Repository**: [subhasishsaha/playstore-review-analyzer](https://github.com/subhasishsaha/playstore-review-analyzer)
- **Issues & Feedback**: [GitHub Issues](https://github.com/subhasishsaha/playstore-review-analyzer/issues)
- **Docker Hub**: [subhasishsaha/playstore-review-analyzer](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
