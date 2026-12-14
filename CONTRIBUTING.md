# Contributing to Scholar-Agent

Thank you for your interest in contributing to **Scholar-Agent (`multi-agent-research-assistant`)**!

## Ways to Contribute

- **Bug reports**: Open a bug report with clear reproduction steps, environment details, and logs.
- **Good first issues**: Check issues labeled [`good first issue`](https://github.com/smit45-m/multi-agent-research-assistant/labels/good%20first%20issue) for well-scoped starting tasks.
- **Document & data loaders**: Add or harden parsers in `app/rag/document_loader.py` and `app/tools/media_input.py`.
- **Privacy & safety guardrails**: Improve prompt-injection filtering, PII redaction (`app/rag/privacy_guard.py`), and air-gapped local model integrations.
- **Evaluations & benchmarks**: Expand golden datasets (`data/benchmarks/`) and DeepEval / regression test coverage (`app/evaluation/`).
- **Frontend UI**: Improve accessibility, themes, and workflow visualizations in `frontend/src/`.

## Local Development Setup

### 1. Fork & Clone

```bash
git clone https://github.com/<your-username>/multi-agent-research-assistant.git
cd multi-agent-research-assistant
```

### 2. Backend Setup (Python 3.11+)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
```

Start the FastAPI backend:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Frontend Setup (Node 22+)

```bash
cd frontend
npm ci
npm run dev
```

## Code Quality Checks

Run these checks locally before opening a pull request—CI enforces them on every PR targeting `main`:

```bash
# Python linting
ruff check app/

# Automated unit & integration tests (uses mongomock, no live DB required)
pytest tests/ -v

# Development router benchmark regression check
python -m app.evaluation.benchmark_runner

# Production frontend build check
cd frontend && npm run build
```

## Pull Request Guidelines

1. Create a focused feature branch from `main` (e.g., `fix/pii-redaction-edge-case` or `feat/bibtex-loader`).
2. Keep pull requests small and focused on one logical change.
3. Add or update tests in `tests/` covering any new behavior or bug fix.
4. Never commit `.env` files, API keys, secrets, or user data.
5. Describe **what** changed, **why**, and **how you verified it** in the PR description.
