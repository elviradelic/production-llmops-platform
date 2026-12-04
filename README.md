# Production LLMOps Platform

A production-oriented LLMOps platform for centralized language model serving, inference management, model reliability, evaluation, and infrastructure automation.

## Current Implementation

- Modular FastAPI backend
- Centralized configuration management
- Application health endpoint
- Model provider abstraction
- Asynchronous Ollama integration
- Model discovery and metadata retrieval
- Local LLM inference with Qwen3
- Token usage and inference performance tracking
- Response normalization and truncation detection
- Provider error and timeout handling
- Automated API and provider testing

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| API Framework | FastAPI |
| ASGI Server | Uvicorn |
| Configuration | Pydantic Settings |
| HTTP Client | HTTPX |
| Model Serving | Ollama |
| LLM | Qwen3:4b |
| Testing | Pytest, Pytest Asyncio |
| Version Control | Git |

## Getting Started

### Prerequisites

- Python 3.11
- Git
- Ollama

### Installation

```powershell
git clone https://github.com/elviradelic/production-llmops-platform.git
cd production-llmops-platform/backend

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

Copy-Item ..\.env.example ..\.env
```

### Model Setup

```powershell
ollama pull qwen3:4b
ollama list
```

### Running the Application

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002 --reload
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health status |
| GET | `/docs` | Interactive API documentation |
| GET | `/redoc` | ReDoc documentation |
| GET | `/openapi.json` | OpenAPI specification |

### Running Local Inference

```powershell
python -m scripts.test_inference
```

The script reports the model response, token usage, and inference performance metrics.

### Running Tests

```powershell
python -m pytest tests/ -v
```

Strict warning validation:

```powershell
python -m pytest tests/ -q -W error
```

## Documentation

- [Local Inference Benchmark](docs/inference-benchmark.md)

## Development Roadmap

- Centralized inference gateway
- Model registry and version management
- Model routing and fallback
- Request management and caching
- Docker and Kubernetes deployment
- Infrastructure as Code
- Monitoring and observability
- Model evaluation and benchmarking
- Security and CI/CD automation
- Management dashboard

## Project Status

Under active development. The backend foundation and local model serving layer are implemented and tested. Inference is currently available through the Python provider and smoke test script.