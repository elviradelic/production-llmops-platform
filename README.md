# Production LLMOps Platform

A production-oriented LLMOps platform designed for centralized language model serving, inference management, model reliability, evaluation, and infrastructure automation.

The project focuses on the operational challenges of deploying and maintaining LLM-powered systems, combining AI infrastructure engineering with DevOps and Site Reliability Engineering practices.

## Current Implementation

- Modular FastAPI backend
- Application factory pattern
- Centralized configuration management
- Environment-based configuration
- Application health endpoint
- Configuration validation
- Asynchronous API testing
- Automated OpenAPI documentation

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| API Framework | FastAPI |
| ASGI Server | Uvicorn |
| Configuration | Pydantic Settings |
| HTTP Client | HTTPX |
| Testing | Pytest, Pytest Asyncio |
| Version Control | Git |

## Getting Started

### Prerequisites

- Python 3.11
- Git

### Installation

```powershell
git clone https://github.com/elviradelic/production-llmops-platform.git
cd production-llmops-platform/backend

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

Copy-Item ..\.env.example ..\.env
```

### Running the Application

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002 --reload
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application health status |
| GET | /docs | Interactive API documentation |
| GET | /redoc | ReDoc API documentation |
| GET | /openapi.json | OpenAPI specification |

### Running Tests

```powershell
python -m pytest tests/ -v
```

Strict warning validation:

```powershell
python -m pytest tests/ -q -W error
```

## Development Roadmap

- Local LLM serving and provider abstraction
- Centralized inference gateway
- Model registry and version management
- Model routing and fallback strategies
- Request management and caching
- Docker and Kubernetes deployment
- Infrastructure as Code
- Inference monitoring and observability
- Model evaluation and benchmarking
- Security and CI/CD automation
- Management dashboard

## Project Status

Under active development.

The current implementation provides the application foundation, configuration layer, and automated testing infrastructure. Model serving and external service integrations are planned for subsequent development stages.

The platform is developed and tested locally, with an emphasis on reproducibility, resource efficiency, and production-oriented engineering practices.