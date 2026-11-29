# Play Store Review Analyzer

[![Docker Image Version](https://img.shields.io/docker/v/subhasishsaha/playstore-review-analyzer/latest?color=2496ED&logo=docker&logoColor=white)](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
[![Docker Pulls](https://img.shields.io/docker/pulls/subhasishsaha/playstore-review-analyzer?color=blue&logo=docker&logoColor=white)](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
[![Image Size](https://img.shields.io/docker/image-size/subhasishsaha/playstore-review-analyzer/latest?color=success&logo=docker&logoColor=white)](https://hub.docker.com/r/subhasishsaha/playstore-review-analyzer)
[![Security Scan](https://img.shields.io/badge/Security-Non--Root%20(UID%201000)-brightgreen)](https://github.com/subhasishsaha/playstore-review-analyzer)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-181717?logo=github&logoColor=white)](https://github.com/subhasishsaha/playstore-review-analyzer)
[![FastAPI](https://img.shields.io/badge/Framework-FastAPI%200.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Play Store Review Analyzer** is an enterprise-grade NLP and LLM analytics platform packaged as a lightweight, production-ready container image. It ingests live user feedback from the Google Play Store, classifies sentiment via an INT8-quantized RoBERTa model, categorizes engineering concerns using an ensemble aspect classifier (Random Forest + XGBoost), and synthesizes prioritized developer remediation plans via local Ollama LLMs.

---

## 🏛️ Architecture Overview

The container employs a **Decoupled Engine Topology**: heavy LLM weights run natively on the host via Ollama, while scraping, neural sentiment classification, aspect tagging, API orchestration, and frontend delivery are encapsulated in a slim, non-root Docker runtime.

```
┌────────────────────────────────────────────────────────────────────────┐
│                              HOST MACHINE                              │
│                                                                        │
│  ┌─────────────────────────┐               ┌────────────────────────┐  │
│  │      Ollama Daemon      │               │   Persistent Storage   │  │
│  │ (Port 11434, GPU/CPU)   │               │   playstore_reviews    │  │
│  └────────────▲────────────┘               └───────────▲────────────┘  │
│               │ (HTTP over bridge)                     │ (Named Volume)│
│               │ host.docker.internal:11434             │ /app/data     │
│  ┌────────────┴────────────────────────────────────────┴────────────┐  │
│  │                 DOCKER CONTAINER (python:3.10-slim)              │  │
│  │                                                                  │  │
│  │  ┌──────────────────────┐              ┌──────────────────────┐  │  │
│  │  │   FastAPI Service    │◄────────────►│  RoBERTa INT8 (CPU)  │  │  │
│  │  │ (GZip, LRU/TTL Cache)│              │  Ensemble RF+XGBoost │  │  │
│  │  └──────────┬───────────┘              └──────────────────────┘  │  │
│  │             │                                                    │  │
│  │  ┌──────────▼───────────┐              ┌──────────────────────┐  │  │
│  │  │   Glassmorphic UI    │              │  JSON Persistence    │  │  │
│  │  │ (SPA Dashboard)      │              │  (Single Structured) │  │  │
│  │  └──────────────────────┘              └──────────────────────┘  │  │
│  └─────────────────────────────────▲────────────────────────────────┘  │
│                                    │ (Port 8000)                       │
│                                    │                                   │
└────────────────────────────────────┼───────────────────────────────────┘
                                     │
                             Client Web / API
```

---

## 💎 Key Capabilities

- **Lightweight Image Footprint**: Bypasses 5+ GB of duplicated container and model bloat by bridging to your host Ollama engine.
- **Low-Latency CPU Inference**: Features dynamic INT8 PyTorch quantization for RoBERTa, delivering sub-second sentiment scoring on standard multi-core CPUs without requiring host GPU pass-through.
- **Multi-Label Aspect Tagging**: Categorizes user friction into five distinct operational domains: `Bugs`, `UI/UX`, `Performance`, `Login Problems`, and `Features`.
- **Hermetic JSON Persistence**: Persists all raw review metadata, inference classifications, aspect tags, and synthesized AI action plans into atomic, structured JSON files.
- **Hardened Security Posture**: Runs strictly as an unprivileged user (`appuser`, UID `1000`), features pre-configured container health probes, and implements POSIX realpath boundary enforcement against path traversal vulnerabilities.
- **Integrated High-Performance Web UI**: Built-in glassmorphic single-page application (SPA) with Chart.js analytics and zero node_modules runtime dependencies.

---

## ⚡ Deployment Guide

### Prerequisites

Ensure Ollama is running on your host machine with an active model:

```bash
# Verify host Ollama service
curl -s http://localhost:11434/api/tags

# Pull the default lightweight model
ollama run qwen3.5:0.8b
```

### Production Run (`docker run`)

Deploy the container with automatic host-gateway bridging and persistent volume mounting:

```bash
docker run -d \
  --name playstore-analyzer \
  --restart unless-stopped \
  -p 8000:8000 \
  --add-host=host.docker.internal:host-gateway \
  -v playstore_reviews_data:/app/data \
  subhasishsaha/playstore-review-analyzer:latest
```

> **Cross-Platform Compatibility Note**:  
> The `--add-host=host.docker.internal:host-gateway` flag injects a DNS entry that maps `host.docker.internal` to the host bridge IP across Linux, Docker Desktop for Windows, and macOS.

---

## 🔧 Production Docker Compose

For orchestrator and server deployments, save the following as `docker-compose.yml`:

```yaml
version: "3.8"

services:
  playstore-analyzer:
    image: subhasishsaha/playstore-review-analyzer:latest
    container_name: playstore-analyzer
    restart: unless-stopped
    ports:
      - "8000:8000"
    extra_hosts:
      - "host.docker.internal:host-gateway"
    environment:
      - PORT=8000
      - OLLAMA_BASE_URL=http://host.docker.internal:11434
      - OLLAMA_MODEL=qwen3.5:0.8b
      - DEFAULT_REVIEW_COUNT=100
      - DEFAULT_LANG=en
      - DEFAULT_COUNTRY=us
    volumes:
      - playstore_reviews_data:/app/data
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 30s

volumes:
  playstore_reviews_data:
    driver: local
```

Start the service:
```bash
docker compose up -d
```

---

## 📋 Configuration Reference

All application parameters are declared declaratively via environment variables:

| Variable | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `PORT` | `int` | `8000` | Port on which the FastAPI ASGI server listens inside the container |
| `OLLAMA_BASE_URL` | `string` | `http://host.docker.internal:11434` | Target URL for host Ollama API communications |
| `OLLAMA_MODEL` | `string` | `qwen3.5:0.8b` | Model identifier used for synthesizing remediation suggestions |
| `DEFAULT_REVIEW_COUNT` | `int` | `100` | Default review count fetched per analysis request (`10`–`500`) |
| `DEFAULT_LANG` | `string` | `en` | ISO 639-1 language code filter for scraping |
| `DEFAULT_COUNTRY` | `string` | `us` | ISO 3166-1 alpha-2 Google Play country storefront code |
| `DATA_DIR` | `string` | `/app/data` | Path to persistent storage root for structured review JSON exports |
| `ROBERTA_MODEL_PATH` | `string` | `roberta-base` | Model identifier or local filesystem path for RoBERTa tokenizer/weights |

---

## 📊 Endpoints & Observability

| Route | Method | Content-Type | Description |
| :--- | :--- | :--- | :--- |
| `/` | `GET` | `text/html` | Glassmorphic visual analytics dashboard |
| `/api/health` | `GET` | `application/json` | Container health and service readiness check |
| `/api/models` | `GET` | `application/json` | Enumerates installed Ollama models available on host |
| `/api/analyze` | `POST` | `application/json` | Primary ETL pipeline: scrape, classify, tag, and synthesize |
| `/docs` | `GET` | `text/html` | Interactive Swagger / OpenAPI 3.0 specification |

### Sample Analysis Request (`POST /api/analyze`)

```bash
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "app_id": "com.spotify.music",
    "sort_order": "Most Relevant",
    "count": 50,
    "ollama_model": "qwen3.5:0.8b"
  }'
```

---

## 💾 Storage & Data Management

Structured review outputs are written to the persistent volume using atomic writes:

```text
/app/data/
└── <app_id>/
    └── <timestamp>_<reviewcount>_<reviewtype>.json
```

### JSON Schema Contract

```json
{
  "app_id": "com.whatsapp",
  "timestamp": "2026-11-30T02:00:00",
  "review_count": 100,
  "sort_order": "most_relevant",
  "reviews": [
    {
      "reviewId": "gp:AOqpTOE...",
      "userName": "Jordan",
      "content": "App constantly crashes on startup after recent update.",
      "score": 1,
      "at": "2026-11-28T14:32:10",
      "appVersion": "2.24.24.78",
      "sentiment": "Negative",
      "tags": "Bugs, Login Problems",
      "labels": ["Bugs", "Login Problems"]
    }
  ],
  "ai-suggestions": "### Suggestions for: Bugs\n1. Review splash screen null-checks..."
}
```

---

## 🔒 Security Specifications

- **Non-Root Execution**: Container process runs under non-root UID `1000` (`appuser`).
- **Path Traversal Mitigation**: Sanitizes all incoming `app_id` strings and validates destination paths using `pathlib.Path.is_relative_to(target_base)`.
- **Request Boundaries**: Request payloads are schema-validated at the network border with strict length and type constraints via Pydantic.
- **Resource Discipline**: In-memory caching uses bounded LRU eviction (`20` entries) with strict TTL expiry (`300s`) to prevent memory saturation.

---

## 📦 Container Lifecycle & Operations

```bash
# Stream live application logs
docker logs -f playstore-analyzer

# Perform container health query
docker inspect --format='{{json .State.Health}}' playstore-analyzer

# Gracefully stop container
docker stop --time=15 playstore-analyzer

# Remove container while preserving named volume
docker rm playstore-analyzer
```

---

## 🤝 Support & Contribution

- **Source Code**: [GitHub - subhasishsaha/playstore-review-analyzer](https://github.com/subhasishsaha/playstore-review-analyzer)
- **Issue Tracker**: [GitHub Issues](https://github.com/subhasishsaha/playstore-review-analyzer/issues)
- **License**: MIT
