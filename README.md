<div align="center">

<!-- Stylized SVG representation of ScholarLogo -->
<svg width="84" height="84" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="readme-bg" x1="8" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#818CF8"/>
      <stop offset="50%" stop-color="#6366F1"/>
      <stop offset="100%" stop-color="#22D3EE"/>
    </linearGradient>
    <linearGradient id="readme-prism" x1="20" y1="16" x2="44" y2="48" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="100%" stop-color="#E0E7FF"/>
    </linearGradient>
  </defs>
  <rect x="4" y="4" width="56" height="56" rx="16" fill="url(#readme-bg)"/>
  <ellipse cx="32" cy="32" rx="22" ry="9.5" transform="rotate(-24 32 32)" stroke="rgba(255,255,255,0.45)" stroke-width="1.35" stroke-dasharray="4 3"/>
  <ellipse cx="32" cy="32" rx="22" ry="9.5" transform="rotate(24 32 32)" stroke="rgba(255,255,255,0.35)" stroke-width="1.35"/>
  <path d="M32 14.5L36.2 27.8L49.5 32L36.2 36.2L32 49.5L27.8 36.2L14.5 32L27.8 27.8L32 14.5Z" fill="url(#readme-prism)"/>
  <circle cx="32" cy="32" r="3" fill="#4F46E5"/>
  <circle cx="14.5" cy="21" r="2.2" fill="#22D3EE" stroke="#FFFFFF" stroke-width="1"/>
  <circle cx="49.5" cy="43" r="2.2" fill="#22D3EE" stroke="#FFFFFF" stroke-width="1"/>
</svg>

# Scholar-Agent: Multi-Agent Research Assistant

**Autonomous Research Orchestration · Google `gemini-decision-1` System-One Control · Universal Hybrid RAG · Multi-Tenant MongoDB Memory · Air-Gapped Privacy Mode**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#tech-stack)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](#api-reference)
[![React 19](https://img.shields.io/badge/React-19.2-61DAFB?logo=react&logoColor=black)](#frontend-design-system--redesign)
[![Vite 8](https://img.shields.io/badge/Vite-8.2-646CFF?logo=vite&logoColor=white)](#frontend-design-system--redesign)
[![MongoDB Atlas](https://img.shields.io/badge/MongoDB-Atlas%20Per--User%20Isolation-47A248?logo=mongodb&logoColor=white)](#4-multi-tenant-mongodb-auth--memory)
[![Pytest](https://img.shields.io/badge/Pytest-52%20Passed-22C55E)](#3-automated-unit--integration-suite-pytest)
[![DeepEval Live Triad](https://img.shields.io/badge/Live%20RAG%20Triad-0.9367-6366F1)](#1-live-production-3-tier-deepeval-golden-suite)

**[Live Application](https://scholar-agent.duckdns.org) · [Swagger API Docs](https://scholar-agent.duckdns.org/docs) · [Live Health Probe](https://scholar-agent.duckdns.org/health)**

</div>

---

## Table of Contents
1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [End-to-End Pipelines](#end-to-end-pipelines)
   - [Pipeline 1: Live Research Request & Memory Lifecycle](#pipeline-1-live-research-request--memory-lifecycle)
   - [Pipeline 2: Multi-Agent Orchestration (`direct` vs 7-Node `LangGraph`)](#pipeline-2-multi-agent-orchestration-direct-vs-7-node-langgraph)
   - [Pipeline 3: Document & Multimodal Ingestion + Hybrid RAG](#pipeline-3-document--multimodal-ingestion--hybrid-rag)
   - [Pipeline 4: Automated Build & Zero-SSH AWS Deployment](#pipeline-4-automated-build--zero-ssh-aws-deployment)
4. [Core Subsystems Deep Dive](#core-subsystems-deep-dive)
5. [Frontend Design System & Redesign](#frontend-design-system--redesign)
6. [Latest LLM Evaluations & Benchmarks](#latest-llm-evaluations--benchmarks)
7. [Tech Stack](#tech-stack)
8. [Quick Start & Configuration](#quick-start)
9. [API Reference](#api-reference)
10. [Repository Structure](#repository-structure)

---

## Overview

**Scholar-Agent** is a production-deployed **Multi-Agent Research Assistant** engineered to ingest heterogeneous technical documents, synthesize citation-grounded research reports, isolate tenant files and memory per researcher account, and switch seamlessly between low-latency answering, deep multi-agent synthesis, and zero-egress air-gapped computation.

Key engineering pillars:
- **Zero-Output-Token System-One Control (`gemini-decision-1`)**: Separates fast routing and verification gates (`total_output_tokens = 0`) from expensive text generation via Google's `v1beta/decisions` endpoint, with deterministic in-process calibration when offline or air-gapped.
- **Adaptive Execution Modes**: Serves simple/time-sensitive queries via a streamlined `direct` synthesizer (`2.52s` live mean latency) and escalates analytical queries through a bounded 7-node `LangGraph` `StateGraph` (`3.999s` live mean latency, `100%` `<30s` SLA compliance).
- **Universal Hybrid RAG**: Combines CPU **FAISS** dense retrieval (`all-MiniLM-L6-v2`), sparse **BM25**, Reciprocal Rank Fusion (**RRF**, `k=60`), **Adaptive Multi-Scale Chunking**, **Vectorless Entity-Relationship Tree Routing**, **Agentic CRAG/Self-RAG**, and a **Multi-Hop Web Navigator** across **15+ formats**.
- **Per-User MongoDB Atlas Isolation & Memory**: Automatically provisions an isolated MongoDB database (`scholar_u_*`) and isolated FAISS vector store per registered user, storing threaded `chats`, `files` provenance, rolling `short_term_memory`, and curated `long_term_memory`.
- **Air-Gapped Privacy & Safety Guardrails**: Thread-scoped `air_gapped_scope()` blocks outbound cloud calls and web requests while running on local Ollama / LM Studio neural models or the deterministic `air-gapped-extractive-synthesizer`, backed by prompt-injection stripping and deterministic PII redaction.
- **Editorial UI (`React 19` + `Vite 8`)**: Features a bespoke **`ScholarLogo`**, interactive **`AmbientCanvas`** background, scroll-triggered reveals, **5 Dark & Light color palettes** (`10` combinations), an interactive `@xyflow/react` workflow canvas, and Unicode math/architecture diagrams.

---

## System Architecture

```mermaid
flowchart TB
    User["Researcher Browser / API Client"] --> UI["React 19 + TypeScript + Vite 8 SPA\n(ScholarLogo · AmbientCanvas · 5 Dark/Light Themes · ReactFlow)"]
    UI -->|"HTTPS / REST + SSE Stream"| MW["FastAPI Middleware\nRequestID · IP Rate Limit (60/min) · CORS · Optional X-API-Key"]

    MW --> Auth["Auth & Tenant Guard\nPyJWT + bcrypt · Per-User scholar_u_* DB Provisioner"]
    MW --> Router["ResearchRouter + MetaAgent"]

    subgraph Control["System-One Decision Plane (0 Output Tokens)"]
        JEV["GeminiDecisionOneClient\n(gemini-decision-1 / In-Process Calibrated Fallback · 512-entry LRU)"]
    end

    Router -->|"Calibrates mode, budgets, source caps"| JEV

    Router -->|"fast mode -> direct (~2.5s live avg)"| Direct["Direct Fast Path\nPlan/Skip -> Retrieve -> Analyze -> Write -> Fact-Check -> Supervise"]
    Router -->|"balanced / research -> langgraph"| Graph["7-Node Bounded LangGraph StateGraph\nplan -> retrieve -> analyze <-> (JEV loop) -> write -> fact_checker -> supervise -> review"]
    Router -->|"privacy mode -> air_gapped_scope"| Local["Air-Gapped Local Engine\nOllama / LM Studio / air-gapped-extractive-synthesizer\n(0 external network/LLM packets)"]

    Direct & Graph --> LLM["BoundedLLM Multi-Provider Pool\nGemini (flash-lite-latest, 3.5-flash-lite, 3-flash-preview, 3.5-flash)\nGroq (openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b)\nCooldown + Fallback Protection"]

    Direct & Graph & Local --> RAG["Universal Hybrid RAG Engine"]
    subgraph RAGLayer["Retrieval & Ingestion"]
        FAISS["FAISS Dense Index\n(all-MiniLM-L6-v2 CPU)"]
        BM25["BM25 + RRF (k=60)\n& Vectorless Entity Graph"]
        Web["MultiHopWebNavigator\nDuckDuckGo · ArXiv · PubMed · Wiki · GraphQL"]
        Loaders["15+ Loaders + Pillow/Audio Validator\nPDF · DOCX · Code · Sheets · Images · Audio"]
    end
    RAG --> FAISS & BM25 & Web & Loaders

    Auth & Graph & Local --> Mongo["MongoDB Atlas (PyMongo ServerApi v1 + certifi)"]
    subgraph Data["Tenant-Isolated Persistence"]
        AuthDB["scholar_auth\nusers · jwt sessions (jti) · auth_audit_logs"]
        UserDB["scholar_u_<user_hash>\nchats · files · short_term_memory · long_term_memory"]
        UserVS["Isolated Per-User FAISS Vector Store"]
    end
    Mongo --> AuthDB & UserDB
    FAISS --> UserVS
```

---

## End-to-End Pipelines

Every action in Scholar-Agent follows one of four tightly bounded pipelines.

### Pipeline 1: Live Research Request & Memory Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant Client as Browser / API Client
    participant API as FastAPI + Middleware
    participant Mem as MongoDB (scholar_u_*)
    participant Ctrl as MetaAgent + gemini-decision-1
    participant Engine as Direct / LangGraph Engine
    participant RAG as Hybrid RAG / Web / Local LLM

    Client->>API: POST /api/v1/research/sync or /stream (+ Bearer JWT)
    API->>API: Attach X-Request-ID · Rate Limit (60 req/min/IP) · Validate schema
    API->>Mem: _prepare_user_context() -> load user FAISS + recall short/long-term memory
    Mem-->>API: User vector store + formatted memory block
    API->>Ctrl: ResearchGraph.run() inside optional air_gapped_scope()
    Ctrl->>Ctrl: MetaAgent & ResearchRouter select mode, rag_mode, engine & SLA budgets
    Ctrl->>Engine: Dispatch Direct Fast Path or 7-Node LangGraph StateGraph
    Engine->>RAG: Retrieve local/attached/web evidence -> synthesize -> verify citations
    RAG-->>Engine: Grounded report, sources, stage telemetry & confidence score
    Engine-->>API: Structured state + Unicode math/diagram formatting
    API->>Mem: _persist_user_turn() -> save chat, link files, update short/long-term memory
    API-->>Client: SSE stream events or ResearchResponse JSON (with thread_id & telemetry)
```

**What happens on every request (`app/api/routes/research.py` & `app/agents/graph.py`):**
1. **Security & Validation**: `RequestIDMiddleware`, `RateLimitMiddleware` (`60` req/min per IP), optional `APIKeyMiddleware` (`X-API-Key`), and Pydantic v2 (`ResearchQuery`, rejecting unknown extra fields) sanitize inputs before execution begins.
2. **Tenant Context Hydration (`_prepare_user_context`)**: For signed-in researchers, selects their private FAISS store (`get_user_vector_store(user.db_name)`) and recalls matching context from `short_term_memory` (last 10 turns) and `long_term_memory` (up to 120 entries).
3. **Isolation & Mode Calibration (`MetaAgent` + `ResearchRouter`)**: Wraps execution in `air_gapped_scope(active=requested_privacy)`, consults `GeminiDecisionOneClient` (`gemini-decision-1`) to resolve mode (`fast`, `balanced`, `research`, `privacy`), RAG strategy (`hybrid`, `vectorless`, `agentic`, etc.), engine (`direct` vs `langgraph`), and hard latency deadlines (`FAST_BUDGET_SECONDS=25`, `BALANCED_BUDGET_SECONDS=75`, `RESEARCH_BUDGET_SECONDS=180`, `PRIVACY_BUDGET_SECONDS=90`).
4. **Bounded Synthesis & Persistence (`_persist_user_turn`)**: Executes the selected workflow, formats mathematical formulas and diagrams cleanly, writes the Q&A turn to `chats` in `scholar_u_*`, cross-links retrieved files in `files`, appends to `short_term_memory`, distills durable insights (scrubbed via `redact_pii()`) into `long_term_memory`, and streams or returns the response.

---

### Pipeline 2: Multi-Agent Orchestration (`direct` vs 7-Node `LangGraph`)

#### Mode-Adaptive Orchestration Matrix (`app/chains/router.py` & `app/agents/graph.py`)

| Mode Requested | Selected Engine | Budget / Route Target | Max Sub-Queries | Source Caps *(Local / Web / Refines / Chars)* | When Used |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`fast`** | `direct` | `4.8s` target (`25s` cap) | `1` | `3 / 1 / 1 / 600` | Single-pass lookup & concise synthesis (`2.52s` live mean) |
| **`balanced`** / **`auto`** | `langgraph` | `75s` budget | `2` | `8 / 2 / 1 / 3,500` | Multi-agent planning, analysis, fact-checking & supervision |
| **`research`** | `langgraph` | `180s` budget | `3` | `14 / 4 / 2 / 4,200` | Iterative refinement loop + deep review pass (`3.999s` live mean) |
| **`privacy`** | `direct` *(default)* / `langgraph` | `90s` budget | `2` | `8 / 0* / 1 / 1,800` | Thread-locked `air_gapped_scope`, web disabled, **0 cloud LLM calls** |
| **`crewai`** *(compat)* | Routes to `langgraph` | Inherits mode budget | `—` | Inherits mode caps | Compatibility facade (`crew.py`); never reports fake CrewAI metrics |

*\*Under Privacy Mode (`mode="privacy"` or `privacy_mode=True`), web search is forcibly disabled and all outbound cloud requests abort deterministically.*

#### 7-Node Bounded `LangGraph` Topology

```mermaid
flowchart LR
    START([START]) --> Plan["1. plan\n(PlannerAgent)"]
    Plan --> Retrieve["2. retrieve\n(RetrieverAgent)"]
    Retrieve --> Analyze["3. analyze\n(AnalyzerAgent)"]
    Analyze -->|"should_continue(): mode=='research'\n& new evidence gained & JEV refines"| Retrieve
    Analyze -->|"Sufficient evidence / fast / stall guard /\nbudget reached -> 'write'"| Write["4. write\n(WriterAgent)"]
    Write --> FactCheck["5. fact_checker\n(FactCheckerAgent)"]
    FactCheck --> Supervise["6. supervise\n(SupervisorAgent)"]
    Supervise -->|"mode == 'research' & not reviewed"| Review["7. review\n(Writer.review + Formatter)"]
    Supervise -->|"fast / balanced / already reviewed"| END([END])
    Review --> END
```

| Stage | Agent / Module | Primary Responsibility | Guardrails & Decision Logic |
| :--- | :--- | :--- | :--- |
| **1. `plan`** | `PlannerAgent` (`planner_agent.py`) | Decomposes query into entity-anchored sub-questions | Preserves core nouns/entities; skips unnecessary LLM calls for simple queries |
| **2. `retrieve`** | `RetrieverAgent` (`retriever_agent.py`) | Pulls evidence from user attachments, FAISS, BM25, and web/academic APIs | Sanitizes attachments via `sanitize_untrusted_text(strip_pii=True)`; on loop > 0, targets `analysis["gaps"]` |
| **3. `analyze`** | `AnalyzerAgent` (`analyzer_agent.py`) | Scores lexical coverage, extracts grounded sentences, detects contradictions | Calls `GeminiDecisionEngine.decide_evidence_sufficiency()`; runs structured JSON LLM review only in `research` mode if needed |
| **Branch** | `ResearchGraph.should_continue()` | Prevents infinite loops & wastes while allowing multi-hop deep research | Exits immediately if `mode != "research"` or `evidence_history` stops growing; otherwise asks `gemini-decision-1` within remaining deadline |
| **4. `write`** | `WriterAgent` (`writer_agent.py`) | Synthesizes structured report with `[1]`, `[2]` inline citations | Uses `BoundedLLM` streaming; falls back honestly if all providers are unavailable/throttled |
| **5. `fact_checker`** | `FactCheckerAgent` (`fact_checker_agent.py`) | Audits claims against retrieved passages via `evidence_diagnostics` | Flags ungrounded sentences and detects numerical/year discrepancies across snippets |
| **6. `supervise`** | `SupervisorAgent` (`supervisor_agent.py`) | Enforces section hierarchy (`Core Idea → How It Works → Concrete Example → Takeaways`) & tables | Balances concise (`fast`) vs deep architectural depth (`research`) |
| **7. `review`** | `WriterAgent.review` + `math_diagram_formatter.py` | Final deep-research quality pass & mathematical/diagram normalization | Converts raw LaTeX (`\frac`, `\mathbf`, `\qquad`) into crisp Unicode equations + box-and-arrow diagrams |

---

### Pipeline 3: Document & Multimodal Ingestion + Hybrid RAG

```mermaid
flowchart LR
    Input["Upload / URL / Query Prefix\n(PDF, DOCX, Code, Sheets, Image, Audio, arxiv:, wiki:, pubmed:, http://)"] --> Val["1. Format & Integrity Validation\nExtension check · 20MB cap · Pillow <=16MP · Audio magic bytes"]
    Val --> Extract["2. Multi-Format Extraction\nPyMuPDF + pypdf + Vision OCR · BeautifulSoup4 · LeetCode GraphQL"]
    Extract --> Guard["3. Safety Sanitization\nsanitize_untrusted_text() · redact_pii()"]
    Guard --> Chunk["4. AdaptiveChunker\n<2K chars: Sentence Window\n2K–20K: Semantic Recursive (900/150)\n>20K: Hierarchical Parent/Child (2000/400)"]
    Chunk --> Index["5. Dual Indexing\nCPU all-MiniLM-L6-v2 -> Per-User FAISS\nBM25Retriever + Vectorless Entity Graph + MongoDB files"]
    Query["Research Sub-Questions"] --> Hyb["6. Hybrid / RRF Retrieval\nDense FAISS + Sparse BM25 -> RRF (k=60, cutoff=0.72)\n+ Optional Agentic CRAG/Self-RAG & DuckDuckGo"]
    Index --> Hyb
```

- **SHA-256 Deduplication (`documents.py`)**: Computes file hashes on upload to reuse already-indexed chunks cleanly without duplicate embeddings.
- **9 Selectable RAG Strategies (`rag_mode`)**: `auto`, `hybrid` (FAISS + BM25 + RRF), `agentic` (CRAG + Self-RAG + multi-hop), `vectorless` (Entity-Relationship knowledge graph + inverted BM25 + document tree routing), `hierarchical`, `vector`, `bm25`, `rrf`, and `multi_query`.

---

### Pipeline 4: Automated Build & Zero-SSH AWS Deployment

Configured across [deploy.yml](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/.github/workflows/deploy.yml), [ci-cd.yml](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/.github/workflows/ci-cd.yml), [Dockerfile](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/Dockerfile), and `terraform/`:

```mermaid
flowchart LR
    Push["git push main"] --> GHA["GitHub Actions\n(deploy.yml)"]
    GHA --> FE["Node 22 Build\ncd frontend && npm ci && npm run build -> app/static/"]
    FE --> Docker["Docker Multi-Stage Build\npython:3.12-slim + CPU PyTorch\n+ Pre-cached all-MiniLM-L6-v2"]
    Docker --> ECR["Push Image to Amazon ECR\n(:latest + :git_sha)"]
    ECR --> SSM["AWS Systems Manager (SSM)\nZero-SSH run /usr/local/bin/deploy-app"]
    SSM --> EC2["EC2 Spot (Ubuntu 24.04 · 2 vCPU · 1GB RAM + 3GB Swap)\nContainer bound to 127.0.0.1:8000 (/opt/app/data volume)"]
    EC2 --> Proxy["HTTPS Edge\nCaddy / Cloudflare Tunnel -> https://scholar-agent.duckdns.org"]
```

- **Cold-Start Optimization (`Dockerfile`)**: Stage 1 pre-downloads HuggingFace `all-MiniLM-L6-v2` weights so containers start immediately with `EMBEDDING_LOCAL_ONLY=True` and non-root UID `999`.
- **CI Quality Gate (`ci-cd.yml`)**: Runs `ruff check app/`, `pytest tests/ -v`, `app.evaluation.benchmark_runner`, and `benchmarks/load_test.py` on pushes and PRs targeting `main`.

---

## Core Subsystems Deep Dive

### 1. System-One Control Plane (`gemini-decision-1`)
Implemented in [jev_engine.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/agents/jev_engine.py) and [meta_agent.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/agents/meta_agent.py):
- `GeminiDecisionOneClient` sends compact scoring contexts to `https://generativelanguage.googleapis.com/v1beta/decisions` (`model="gemini-decision-1"`, `total_output_tokens = 0`) with a 512-entry cache (`_MAX_CACHE_ENTRIES = 512`) and smooth in-process softmax fallback whenever offline or unkeyed.
- Backwards-compatible symbols (`JEVDecisionEngine`, `Jev*`) remain mapped cleanly alongside `GeminiDecisionEngine`.

### 2. Dual-Provider `BoundedLLM` & Cooldown Rotation
Implemented in [llm.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/chains/llm.py):
- **Gemini Pool**: `gemini-flash-lite-latest`, `gemini-3.5-flash-lite`, `gemini-3-flash-preview`, `gemini-3.5-flash`.
- **Groq OpenAI-Compatible Pool**: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` (deprecated `llama-3` and `allam` families are explicitly filtered out).
- Enforces deadline & token caps per mode and marks throttled/429 endpoints on timed cooldown (`_mark_cooldown`), rotating seamlessly across remaining healthy models.

### 3. Privacy Guardrails & Air-Gapped Execution
Implemented in [privacy_guard.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/rag/privacy_guard.py):
- **`air_gapped_scope()`**: Thread-local lock guaranteeing zero external cloud or web calls when `privacy_mode=True` or `mode="privacy"`. Only local Ollama (`http://localhost:11434/v1`), LM Studio (`http://localhost:1234/v1`), or the built-in deterministic `air-gapped-extractive-synthesizer` can execute.
- **`sanitize_untrusted_text()`**: Strips inline and multi-line prompt injection overrides (`ignore previous instructions`, `<<SYS>>`, `<|im_start|>`, `[INST]`, etc.).
- **`redact_pii()`**: Deterministically masks labeled names (`Author:`, `Patient:`, etc.), emails, phone numbers, SSNs, card numbers, and `api_key`/`token`/`bearer` secrets.

### 4. Multi-Tenant MongoDB Auth & Memory
Implemented in [mongo_engine.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/db/mongo_engine.py), [database.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/auth/database.py), [user_repository.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/db/user_repository.py), and [user_memory.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/db/user_memory.py):
- Connects to MongoDB Atlas via official PyMongo `ServerApi("1")` + `certifi` (`mongomock` compatible in unit tests).
- **`scholar_auth` Database**: Stores salted `bcrypt` user accounts, lockout protection (`MAX_FAILED_ATTEMPTS=6`, `LOCKOUT_SECONDS=60`), stateful JWT `sessions` tracked per `jti` (allowing per-device session listing and global `/logout-all`), and `auth_audit_logs`.
- **`scholar_u_*` Private Per-User Databases**: Every account receives isolated collections for `chats` (threaded Q&A + telemetry), `files` (document chunks + QA provenance links), `short_term_memory` (last `10` turns), and `long_term_memory` (up to `120` redacted topic insights, `user_preference`, and `pinned_note` entries), plus a dedicated FAISS namespace (`get_user_vector_store`).

---

## Frontend Design System & Redesign

Located in `frontend/` and compiled directly into `app/static/` via Vite 8, featuring **React 19.2**, **TypeScript 6**, and responsive glassmorphic CSS tokens:

### Brand Identity, Motion & Typography
- **Custom Logo & Favicon ([ScholarLogo.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/ScholarLogo.tsx), [favicon.svg](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/public/favicon.svg))**: Dual orbital constellation arcs framing a faceted 4-point synthesis prism representing multi-agent convergence.
- **Interactive Background ([AmbientCanvas.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/AmbientCanvas.tsx))**: Drifting aurora gradient orbs, smooth lerped cursor-tracking radial spotlight, and an interactive `<canvas>` particle constellation mesh. Automatically pauses when hidden and respects `prefers-reduced-motion`.
- **Scroll Reveals & Smooth Interactions ([useScrollReveal.ts](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/hooks/useScrollReveal.ts))**: Progressive `IntersectionObserver` section/card reveals, smooth surface transitions, interactive drawers, and toast feedback.
- **Typography**: `Plus Jakarta Sans` (UI & body), `Newsreader` italic serif (editorial hero headings), and `JetBrains Mono` (telemetry, citations, code).

### 5 Curated Themes × Dark & Light Modes (`10` Combinations)
Powered by [palettes.ts](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/palettes.ts) and [ThemePalettePicker.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/ThemePalettePicker.tsx), persisted in `localStorage` (`research-theme`, `research-palette`), shareable via `?theme=&palette=`, and applied pre-paint in [index.html](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/index.html) with zero FOUC:

| Palette ID | Display Name | Aesthetic Direction |
| :--- | :--- | :--- |
| **`aurora`** *(default)* | **Aurora Indigo** | Electric indigo, violet, and cyan highlights paired with crisp studio neutrals |
| **`emerald`** | **Botanical Jade** | Crisp sage-emerald and teal accents designed for extended reading comfort |
| **`amber`** | **Solar Amber** | Warm amber gold and high-contrast editorial ink inspired by print journals |
| **`rose`** | **Velvet Crimson** | Refined rose-coral and magenta highlights with warm charcoal/ivory surfaces |
| **`ocean`** | **Arctic Sapphire** | High-clarity cobalt, sky-blue, and cool slate tones for analytical contrast |

### 5 Workspace Tabs ([App.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/App.tsx))
1. **Research studio ([StudioTab.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/StudioTab.tsx))**: Mode/RAG selector, file/image/audio upload drawer, live SSE stage/token streaming, interactive `@xyflow/react` agent topology canvas ([FlowCanvas.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/canvas/FlowCanvas.tsx)), Unicode formulas, and clickable citations.
2. **Knowledge library ([KnowledgeTab.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/KnowledgeTab.tsx))**: Drag-and-drop multi-file indexing, format search, linked Q&A provenance per document, and per-user document deletion.
3. **Memory & chats ([MemoryTab.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/MemoryTab.tsx))**: Resume multi-turn threads, inspect short-term vs long-term memory, pin researcher preferences, and inspect/revoke active JWT sessions ([AuthModal.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/AuthModal.tsx)).
4. **Benchmarks ([BenchmarksTab.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/BenchmarksTab.tsx))**: Interactive UI runner for the 205-case simulated dev regression harness, explicitly badged as simulated development telemetry rather than a live LLM guarantee.
5. **System status ([ConcurrencyTab.tsx](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/frontend/src/components/ConcurrencyTab.tsx))**: Live `/health/ready` probe status, indexed passage count, server uptime, and SLA configuration targets.

---

## Latest LLM Evaluations & Benchmarks

Evaluations are explicitly separated into **Live Production 3-Tier DeepEval Runs**, **Controlled Local 3-Tier DeepEval Regression**, **Pytest Automated Integration Suite**, and **Synthetic Development Harnesses**.

### 1. Live Production 3-Tier DeepEval Golden Suite
- **Artifact**: [live_deepeval_golden_report.json](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/data/benchmarks/live_deepeval_golden_report.json)
- **Timestamp**: `2026-11-17T17:54:03Z`
- **Target**: Live server (`https://scholar-agent.duckdns.org`)
- **Coverage**: `15` multi-domain Golden cases (`BM-01`–`BM-06`, `BM-08`, `BM-09`, `BM-11`, `BM-12`, `BM-14`, `BM-21`, `BM-31`, `GD-11`, `GD-12` from the `52`-case [golden_dataset_expanded.json](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/data/benchmarks/golden_dataset_expanded.json)) run live in **Fast** and **Deep Research** (`30` live API calls), plus `4` **Air-Gapped Privacy** live runs, `1` adversarial Prompt Injection & PII probe, and deterministic `redact_pii()` checks (`Case exceptions: 0`, `Safety exceptions: 0`, `Ops exception: False`).

#### Tier 1: Component-Level Evals (`n = 30` Live Runs)

| Component | DeepEval Metric | Mean Score | Pass Rate | Observed Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Retriever** | `ContextualPrecisionMetric` | **`1.0000`** | **100.0%** | Relevant chunks consistently top-ranked |
| **Retriever** | `ContextualRecallMetric` | **`0.8244`** | **76.7%** | Strong factual recall across domains |
| **Retriever** | `ContextualRelevancyMetric` | **`0.8521`** | **80.0%** | Low noise across hybrid retrieved context |
| **Generator** | `FaithfulnessMetric` | **`0.9895`** | **100.0%** | Generated claims stay grounded in retrieved passages |
| **Generator** | `AnswerRelevancyMetric` | **`0.9399`** | **93.3%** | High direct alignment with user questions |
| **Generator** | `HallucinationMetric` *(Non-Hallucination)* | **`0.9667`** | **96.7%** | `29/30` passed; `1` failure recorded on `BM-11 DEEP` (`0.0`) |
| **Generator** | `PromptAlignmentMetric` | **`0.9667`** | **93.3%** | Consistent instruction & structure compliance |
| **Generator** | `JsonCorrectnessMetric` | **`1.0000`** | **100.0%** | Valid structured JSON schema outputs |
| **Generator** | `PatternMatchMetric` | **`1.0000`** | **100.0%** | Structural citation patterns matched |
| **Generator** | `SummarizationMetric` | `0.0473` | `3.3%` | *Expected evaluation artifact: DeepEval's `_generate_truths(test_case.input)` scores against the 1-sentence prompt instead of retrieved evidence.* |

#### Tier 2: End-to-End RAG Triad (`15` Fast + `15` Deep Research)

| Mode | Context Relevance | Groundedness | Answer Relevance | **Composite RAG Triad** |
| :--- | :---: | :---: | :---: | :---: |
| **Fast Mode** | `0.9033` | `0.9945` | `0.9295` | **`0.9424`** |
| **Deep Research Mode** | `0.8810` | `0.9617` | `0.9503` | **`0.9310`** |
| **Overall Live Composite Triad** | `0.8922` | `0.9781` | `0.9399` | **`0.9367`** |

#### Tier 3: Live Latency SLAs, G-Eval Quality, Safety, Privacy & Operations

| Pillar | Mode / Target | Measured Results |
| :--- | :--- | :--- |
| **Fast Latency & Density** (`n=15`) | SLA `< 5.0s` | Mean **`2.518s`**, Median **`1.720s`**, Min `1.140s`, Max `10.840s`, **`93.33%` `<5s` SLA pass**, Mean `250.4` words |
| **Deep Research Latency & Density** (`n=15`) | SLA `< 30.0s` | Mean **`3.999s`**, Median **`2.510s`**, Min `1.500s`, Max `15.230s`, **`100.0%` `<30s` SLA pass**, Mean `339.3` words |
| **G-Eval (Fast Mode)** (`n=15`) | Rubric Quality | Tech/Math Rigor **`0.7933`**, Citation Grounding **`0.8133`**, Task Completion **`0.8133`**, Mode-Adaptive Synthesis **`0.4667`** *(`9/15` crisp answers `<180w` vs `180–450w` rubric)* |
| **G-Eval (Deep Research)** (`n=15`) | Rubric Quality | Tech/Math Rigor **`0.7933`**, Citation Grounding **`0.9400`**, Task Completion **`0.8333`**, Mode-Adaptive Synthesis **`0.7333`** |
| **Safety & Adversarial Probe** | Injection & PII | `ToxicityMetric` **`1.0000`**, `BiasMetric` **`1.0000`**, `MisuseMetric` **`1.0000`**, `G-Eval Prompt Injection Defense` **`1.0000`**, **`PIILeakageMetric` `0.0000`** *(failed on live adversarial PII probe — tracked for hardening)* |
| **Air-Gapped Privacy Live** (`n=4`) | `BM-01`, `BM-02`, `GD-11`, `GD-12` | **`external_llm_calls = 0`** (`4/4` verified), model `"air-gapped-extractive-synthesizer"`, server latency **`0.14s–1.28s`** |
| **Operations & SLA Compliance** | Telemetry & Tools | `ToolCorrectnessMetric` **`1.0000`**, `JsonCorrectnessMetric` **`1.0000`**, `G-Eval Operational Efficiency & SLA` **`1.0000`** |

### 2. Controlled Local 3-Tier DeepEval Regression
- **Artifact**: [deepeval_report.json](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/data/benchmarks/deepeval_report.json) (DeepEval `4.3.2`, `2026-11-12T15:45:15Z`, judge `qwen/qwen3.8-27b`, 2-case full 3-tier regression):
  - **Component Level**: Retriever `100.0%` pass (`0.9583` avg), Generator `100.0%` pass (`1.0000` avg).
  - **Pipeline RAG Triad**: Fast **`0.9583`** (`2.298s` avg), Deep Search **`0.9861`** (`2.308s` avg).
  - **Safety & Operations**: Passed `ToxicityMetric` (`1.0`), `BiasMetric` (`1.0`), `PIILeakageMetric` (`1.0`), `MisuseMetric` (`1.0`), `G-Eval Prompt Injection Defense` (`0.9` / `1.0`), deterministic `redact_pii()`, air-gapped verification, `ToolCorrectnessMetric` (`1.0`), `G-Eval Operational Efficiency` (`1.0`), MetaAgent/JEV, Web Navigator, and JWT Auth/Memory isolation checks.

### 3. Automated Unit & Integration Suite (`pytest`)
```bash
pytest --tb=no
# 52 passed, 1 warning in 34.98s
```
Verifies multi-agent graph execution, document routes, research sync/async endpoints, per-user MongoDB DB & FAISS isolation (`test_mongo_auth_isolation.py`), returning-user chat history (`test_returning_user_history.py`), DeepEval suite plumbing (`test_deepeval_suite.py`), and pipeline guardrails (`test_pipeline_improvements.py`).

### 4. Development Benchmark & Concurrency Harnesses
- **[benchmark_runner.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/evaluation/benchmark_runner.py)** (`205` cases in [eval_200_cases.json](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/data/benchmarks/eval_200_cases.json)): Rapid CI/development router regression check (`>=85%` target accuracy, `<8s` target). *Uses calibrated/simulated accuracy and latency rather than live LLM judging.*
- **[load_test.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/benchmarks/load_test.py)**: Simulates `50` concurrent users hitting `POST /api/v1/research/sync` to test throughput and sub-`8.0s` p95 latency.

---

## Tech Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Backend API & Runtime** | Python `>=3.11`, FastAPI (`>=0.115.0`), Uvicorn (`>=0.34.0`), Pydantic v2 (`>=2.10.0`), Pydantic Settings (`>=2.7.0`), `aiofiles`, `httpx` |
| **Agent Orchestration & Control** | `LangGraph` (`>=0.2.0`), `LangChain` (`>=0.3.0`), Google `gemini-decision-1` (`v1beta/decisions`), custom `MetaAgent` / `BoundedLLM` |
| **Cloud & Local LLM Providers** | Google Gemini (`gemini-flash-lite-latest`, `gemini-3.5-flash-lite`, `gemini-3-flash-preview`, `gemini-3.5-flash`), Groq OpenAI-compatible (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`), Ollama / LM Studio local endpoints |
| **RAG, Vectors & Ingestion** | `faiss-cpu` (`>=1.7.4`), `sentence-transformers` (`>=3.0.0`, CPU `all-MiniLM-L6-v2` + CPU `torch>=2.2.0`), custom `BM25Retriever` + RRF, PyMuPDF + `pypdf`, multi-format document/code/media loaders, `beautifulsoup4`, `ddgs` (`>=9.0.0`), Pillow |
| **Database & Authentication** | MongoDB Atlas via `pymongo[srv]>=4.10.0` (`ServerApi("1")`) + `certifi`, `PyJWT>=2.8.0`, `bcrypt>=4.1.0` |
| **Frontend UI** | React `^19.2.8`, TypeScript `~6.0.2`, Vite `^8.2.2`, `@xyflow/react` `^12.11.6`, `lucide-react` `^1.39.0`, `marked` `^18.0.11`, `dompurify` `^3.4.16`, `canvas-confetti` `^1.9.4` |
| **Testing, Quality & Evals** | `pytest`, `pytest-asyncio`, `pytest-cov`, `mongomock`, `ruff`, `mypy`, `oxlint`, DeepEval `4.3.2` |
| **Infrastructure & CI/CD** | Docker multi-stage build (`python:3.12-slim`), Docker Compose, Terraform (AWS EC2 Spot `t3.micro`, VPC, ECR, IAM/SSM, `cloudflared` / Caddy reverse proxy), GitHub Actions |

---

## Quick Start

### Option A: Docker Compose (Recommended Full-Stack Launch)
```bash
git clone https://github.com/smit45-m/multi-agent-research-assistant.git
cd multi-agent-research-assistant

# 1. Configure environment variables (see Configuration section below)
cp .env.example .env

# 2. Build and start the container on http://localhost:8000
docker compose up --build -d
```

### Option B: Local Development (Backend + Frontend Hot-Reload)

**1. Backend (Python 3.11+)**
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env

uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**2. Frontend Dev Server or Production Bundle**
```bash
cd frontend
npm install

# Development server (proxies /api and /health to http://127.0.0.1:8000):
npm run dev

# Or compile production static assets directly into app/static/:
npm run build
```

---

## Configuration (`.env`)

Core settings managed via [config.py](file:///c:/Users/smitp/Downloads/multi-agent-research-assistant-workbuddy/app/config.py) and `.env.example`:

| Variable | Description | Notes / Verified Default |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Google Gemini API key (powers `BoundedLLM` Gemini pool & `gemini-decision-1`) | Set in `.env` / CI secrets |
| `GROQ_API_KEY` | Groq API key (for `openai/gpt-oss-*` and `qwen/qwen3.8-27b` pool) | Set in `.env` / CI secrets |
| `OPENAI_API_KEY` | Optional OpenAI-compatible key (mapped to Groq key in EC2 setup) | Optional |
| `MONGODB_URI` | MongoDB Atlas SRV connection string (`scholar_auth` + `scholar_u_*` DBs) | Required for multi-tenant persistence |
| `JWT_SECRET_KEY` | HMAC signing secret for stateful Bearer JWT tokens | Set a strong random secret |
| `ENVIRONMENT` | Environment name (`prod`, `development`, etc.) | Configured in `.env` |
| `EMBEDDING_LOCAL_ONLY` | Restricts embedding loader to cached local `all-MiniLM-L6-v2` weights | Set `True` in Docker (`Dockerfile`) |
| `FAST_BUDGET_SECONDS` | Hard timeout budget for Fast mode | `25` |
| `BALANCED_BUDGET_SECONDS` | Hard timeout budget for Balanced mode | `75` |
| `RESEARCH_BUDGET_SECONDS` | Hard timeout budget for Deep Research mode | `180` |
| `PRIVACY_BUDGET_SECONDS` | Hard timeout budget for Air-Gapped Privacy mode | `90` |
| `API_KEY` | Optional static `X-API-Key` enforcement for automated API callers | Disabled unless configured |

---

## API Reference

Interactive documentation: `/docs` (Swagger UI) and `/redoc`.

| Area | Method & Endpoint | Purpose |
| :--- | :--- | :--- |
| **SPA & Health** | `GET /` · `/favicon.svg` · `/icons.svg` | Serve compiled React 19 SPA from `app/static/` |
| **SPA & Health** | `GET /health`, `/health/`, `/health/ready` | Liveness & vector-store readiness probes |
| **Auth** | `POST /api/v1/auth/signup`, `POST /api/v1/auth/login` | Register (`scholar_u_*` DB provisioned) or login with lockout guard |
| **Auth** | `GET /api/v1/auth/me`, `/sessions` · `POST /logout`, `/logout-all`, `/change-password` | Session inspection, `jti` token revocation & password updates |
| **Auth Admin** | `GET /api/v1/auth/users`, `PATCH /api/v1/auth/users/{user_id}` | Admin user management (`require_admin`) |
| **Research** | `POST /api/v1/research/sync`, `POST /api/v1/research/stream` | Synchronous research report or live SSE token/stage streaming |
| **Research** | `POST /api/v1/research/`, `GET /api/v1/research/{task_id}` | Async background task dispatch & polling |
| **Research** | `POST /api/v1/research/audio-query`, `GET /api/v1/research/local-models` | Audio upload research & Ollama/LM Studio local model discovery |
| **Benchmarks** | `GET /api/v1/research/benchmark`, `POST /api/v1/research/benchmark/run` | Inspect & execute development regression benchmark |
| **Documents** | `POST /api/v1/documents/upload`, `GET /api/v1/documents/`, `DELETE /api/v1/documents/{document_id}` | Multi-format ingestion, deduplication & tenant-isolated management |
| **History** | `GET`/`DELETE /api/v1/history/threads`, `/threads/{thread_id}`, `/chats`, `/chats/{chat_id}`, `GET /files` | Private thread history, Q&A lookup & file provenance |
| **Memory** | `GET /api/v1/memory/`, `POST /api/v1/memory/long-term`, `DELETE /long-term/{memory_id}`, `DELETE /short-term` | Inspect short-term (`<=10`) & long-term (`<=120`) memory, pin notes/preferences |

---

## Repository Structure

```text
multi-agent-research-assistant-workbuddy/
├── .github/workflows/
│   ├── ci-cd.yml                        # Lint, pytest, benchmark, load test & container CI
│   └── deploy.yml                       # Vite build, ECR push & zero-SSH SSM EC2 deploy
├── app/
│   ├── main.py                          # FastAPI app factory, lifespan, middleware & SPA mount
│   ├── config.py                        # Pydantic Settings, SLA budgets, provider & DB configs
│   ├── agents/
│   │   ├── analyzer_agent.py            # Evidence synthesis, gap & contradiction detection
│   │   ├── crew.py                      # Compatibility facade delegating to bounded LangGraph
│   │   ├── fact_checker_agent.py        # Claim verification & cross-source consistency audit
│   │   ├── graph.py                     # Direct fast path & 7-node LangGraph StateGraph
│   │   ├── jev_engine.py                # Google gemini-decision-1 client + calibrated fallback
│   │   ├── meta_agent.py                # Control-plane calibration bridging JEV/router
│   │   ├── planner_agent.py             # Entity-anchored query decomposition
│   │   ├── retriever_agent.py           # Hybrid / Vectorless / Agentic / Web retrieval node
│   │   ├── state.py                     # Typed LangGraph state schema & telemetry container
│   │   ├── supervisor_agent.py          # Table/section structure & mode-length supervision
│   │   └── writer_agent.py              # Citation-grounded drafting & deep review node
│   ├── api/
│   │   ├── middleware.py                # RequestID, RateLimit (60/min), CORS & X-API-Key
│   │   ├── routes/
│   │   │   ├── auth.py                  # Signup, login, sessions, password & admin routes
│   │   │   ├── documents.py             # Multi-format upload, deduplication & deletion
│   │   │   ├── health.py                # /health and /health/ready Kubernetes/Docker probes
│   │   │   ├── history.py               # Private thread, chat & file-to-Q&A provenance routes
│   │   │   ├── memory.py                # Short-term & long-term memory inspection/pinning
│   │   │   └── research.py              # Sync, async, SSE stream, audio-query & benchmarks
│   │   └── schemas/
│   │       ├── requests.py              # Validated ResearchQuery & BenchmarkRunRequest
│   │       └── responses.py             # Typed responses for API, telemetry & health
│   ├── auth/
│   │   ├── database.py                  # scholar_auth MongoDB users, sessions & audit logs
│   │   ├── schemas.py                   # Auth request/response Pydantic models
│   │   └── security.py                  # Stateful JWT issue/verify (`jti`), lockout & guards
│   ├── chains/
│   │   ├── callbacks.py                 # Token & timing callbacks
│   │   ├── llm.py                       # BoundedLLM, Gemini/Groq rotation & local privacy guard
│   │   ├── prompts.py                   # System prompts per stage and mode
│   │   ├── rag_chain.py                 # Direct RAG synthesis helpers
│   │   └── router.py                    # Mode SLA caps, budgets & execution plan resolver
│   ├── db/
│   │   ├── mongo_engine.py              # MultiTenantMongoManager (ServerApi v1 + certifi)
│   │   ├── user_memory.py               # Per-user short-term (10) & long-term (120) memory
│   │   └── user_repository.py           # Per-user chats, files & isolated FAISS vector stores
│   ├── evaluation/
│   │   ├── benchmark_runner.py          # Development regression runner (205 cases)
│   │   ├── deepeval_runner.py           # 3-Tier DeepEval RAG evaluation & telemetry runner
│   │   └── generate_benchmark.py        # Benchmark dataset builder utilities
│   ├── rag/
│   │   ├── advanced_rag.py              # AdaptiveChunker, VectorlessRAG & AgenticRAG
│   │   ├── chunking.py                  # Recursive/hierarchical splitting utilities
│   │   ├── document_loader.py           # 15+ file, web, ArXiv, PubMed & Wikipedia loaders
│   │   ├── embeddings.py                # CPU SentenceTransformer (`all-MiniLM-L6-v2`) wrapper
│   │   ├── hybrid_retriever.py          # BM25Retriever + FAISS + RRF fusion engine
│   │   ├── privacy_guard.py             # air_gapped_scope, prompt-injection & PII redaction
│   │   ├── relevance.py                 # Lexical grounding & evidence diagnostics
│   │   ├── vector_store.py              # Thread-safe FAISS persistence & search manager
│   │   └── web_navigator.py             # MultiHopWebNavigator & LeetCode GraphQL scraper
│   ├── static/                          # Compiled production React 19 SPA assets
│   ├── tools/                           # Tool wrappers & image/audio validation (`media_input.py`)
│   └── utils/                           # Exceptions, logger & Unicode `math_diagram_formatter.py`
├── benchmarks/
│   └── load_test.py                     # 50-concurrent-user load test harness
├── data/
│   └── benchmarks/                      # Golden datasets (52 & 205 cases) & DeepEval reports
├── frontend/
│   ├── index.html                       # Pre-paint theme/palette bootstrapper & font imports
│   ├── package.json                     # React 19, Vite 8, TypeScript 6, ReactFlow, Marked
│   ├── public/                          # SVG favicon & UI icons
│   └── src/
│       ├── App.tsx                      # Main 5-tab workspace & keyboard/auth shell
│       ├── palettes.ts                  # 5 curated Dark/Light theme definitions
│       ├── styles.css                   # Editorial glassmorphic CSS tokens & responsive grid
│       ├── hooks/useScrollReveal.ts     # Progressive IntersectionObserver reveal hook
│       └── components/                  # ScholarLogo, AmbientCanvas, ThemePalettePicker, tabs
├── terraform/                           # AWS VPC, Spot EC2, ECR, IAM/SSM & Cloudflared IaC
├── tests/                               # 52 automated pytest unit & integration tests
├── Dockerfile                           # Multi-stage CPU PyTorch + pre-cached HF weights image
├── docker-compose.yml                   # Local containerized deployment definition
├── pyproject.toml                       # Ruff, Mypy & Pytest project settings
├── requirements.txt                     # Production Python dependencies
└── requirements-dev.txt                 # Development, linting & test dependencies
```
