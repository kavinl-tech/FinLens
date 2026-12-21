# FinAudit-Agent

**An Industrial-Grade Multi-Agent Financial Report Risk Screening & Cross-Period Anomaly Audit System**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-red.svg)](https://qdrant.tech/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL_16-336791.svg)](https://www.postgresql.org/)
[![Langfuse](https://img.shields.io/badge/Observability-Langfuse-purple.svg)](https://langfuse.com/)

## Overview

**FinAudit-Agent** is an automated financial auditing assistant designed to detect cross-period financial anomalies and disclosure inconsistencies across multi-year listed company annual reports (2023–2025 A-share filings).

Unlike naive "chat-with-PDF" RAG demos that chunk financial tables into plain text—often resulting in arithmetic hallucinations and missed multi-year trends—FinAudit-Agent adopts a **Dual-Track Data Architecture (SQL + Hybrid Vector RAG)** combined with a **LangGraph Multi-Agent Workflow** and an **Isolated Python Calculation Sandbox**. It cross-examines quantitative financial metrics against qualitative Management Discussion & Analysis (MD&A) narratives and outputs structured audit briefs with mandatory `[Year P#]` page-level citations.

---

## System Architecture

```text
                       [ Web Frontend (HTML / Tailwind / Marked.js) ]
                                             │ HTTP / SSE Stream
                                             ▼
                        [ FastAPI Backend (/companies, /audit/stream) ]
                         │                                           │
        ┌────────────────┴──────────────┐                            ▼
        ▼ (Offline Ingestion Pipeline)  ▼ (Online LangGraph Multi-Agent Engine)
┌──────────────────────┐        ┌──────────────────────────────────────────────────────┐
│ Dual-Track PDF Parser│        │ 1. Quant Agent: Query SQL + Python Sandbox Calc      │
│ (pdfplumber + fitz)  │        │ 2. Text RAG Agent: Hybrid Search + BGE-Reranker      │
└──────────┬───────────┘        │ 3. Critic Auditor: Cross-verify & Reflection Loop    │
     ┌─────┴──────┐             │ 4. Report Agent: Structured Brief + [Year P#] Cite   │
     ▼            ▼             └──────────────────────────────────────────────────────┘
[PostgreSQL]  [Qdrant]                       │                │                │
(13 Metrics)  (MD&A Chunks)                  ▼                ▼                ▼
                                    [Python Sandbox]    [Redis Cache]    [Langfuse Trace]
```

---

## Key Features

- **Dual-Track Ingestion Pipeline (`SQL + Hybrid Vector`)**:
  - **Structured Track (PostgreSQL)**: Extracts 13 core accounting indicators across income statements and balance sheets (Revenue, Net Profit, Deducted Net Profit, Operating Cash Flow, Total Assets, Net Assets, Operating Cost, Cash, Short/Long-Term Borrowings, Accounts Receivable, Inventory, Goodwill) via `pdfplumber`, handling note-column offsets and preserving exact page numbers.
  - **Unstructured Track (Qdrant)**: Parses narrative sections via `PyMuPDF` into metadata-tagged chunks (`company_code`, `fiscal_year`, `page_num`) for precision-filtered retrieval.
- **Two-Stage Hybrid Retrieval & Cross-Encoder Reranking**:
  - Combines **Dense Vector Recall** with **Qdrant `MatchText` Lexical Recall** to prevent terminology drift on domain terms (e.g., *Accounts Receivable*, *Inventory Write-down*), followed by **`BAAI/bge-reranker-v2-m3`** reranking (with automatic hybrid weighted fallback).
- **Zero Math Hallucination via Python Sandbox**:
  - The **Quant Agent** queries multi-year metrics from PostgreSQL and dynamically generates Python scripts executed inside a restricted sandbox (`safe_builtins`) to compute YoY growth rates, Operating Cash Flow-to-Net Profit ratios, and divergence flags.
- **Multi-Agent Collaboration with Self-Reflection (LangGraph)**:
  - **Quant Agent** → **Text RAG Agent** → **Critic Auditor** (cross-verifies numbers against management commentary and triggers a bounded self-reflection retrieval loop when evidence gaps arise) → **Report Agent** (enforces calibrated risk-rating rubrics and `[Year P#]` citations).
- **Production Engineering & Observability**:
  - **Real-Time SSE Streaming**: Streams node-by-node execution progress and expandable sandbox code to the web UI via FastAPI `astream(stream_mode="updates")`.
  - **Redis Result Caching**: Caches audit traces and reports (`24h TTL`), cutting repeat query latency to `< 30 ms` with zero token cost.
  - **Langfuse & Local Latency Tracing**: Tracks end-to-end execution traces and latency metrics (`logs/audit_traces.jsonl`).

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Agent Orchestration** | LangGraph, LangChain | Stateful multi-agent workflow, conditional routing, bounded self-reflection |
| **Backend & Streaming** | FastAPI, Uvicorn, Pydantic | Async REST APIs, Server-Sent Events (SSE) real-time progress streaming |
| **Document Parsing** | `pdfplumber`, `PyMuPDF` (`fitz`) | Financial table extraction and page-indexed text chunking |
| **Storage & Vector DB** | PostgreSQL 16, Qdrant, Redis | Structured multi-year metrics, metadata-filtered hybrid retrieval, caching |
| **Reranking & Eval** | `BAAI/bge-reranker-v2-m3`, LLM-as-a-Judge | Cross-encoder reranking, retrieval ablation, inquiry-letter blind benchmarking |
| **Observability & Infra** | Langfuse v3, `uv`, Docker Compose | Trace monitoring, fast dependency management, full-stack containerization |

---

## Benchmark & Evaluation Results

Evaluated against real 2023–2025 A-share annual reports paired with official **Stock Exchange Annual Report Inquiry Letters (年报监管问询函)** as blind ground truth, alongside *Kweichow Moutai (`600519`)* as a healthy control group.

### 1. Retrieval Pipeline Ablation (`eval/run_retrieval_ablation.py`)

| Retrieval Strategy | Hit@5 | MRR@5 | Avg Latency |
| :--- | :---: | :---: | :---: |
| Baseline (Dense Vector Only) | 100.0% | 0.7542 | 194.4 ms |
| **v0.3 (Hybrid Dense+Lexical + Rerank)** | **100.0%** | **0.9375 (+24.3%)** | 477.0 ms |

### 2. End-to-End Multi-Agent Audit Evaluation (`eval/run_e2e_eval.py`)

- **Average Inquiry-Letter Risk Recall**: `100.0%`
- **Average Faithfulness (LLM-as-a-Judge)**: `5.0 / 5.0`
- **Healthy Control False-Positive Rate (FPR)**: `0.0%` (reduced from `100.0%` after risk-rubric calibration)

| Company | Cohort | Risk Rating Accuracy | Inquiry-Letter Recall | Faithfulness | Page Citations | E2E Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shanghai Yanpu (`605128`)** | Anomaly Target | Accurate (Medium) | **100.0%** | 5 / 5 | 21 | 27.35s |
| **Chipone / Mingwei (`688699`)** | Anomaly Target | Accurate (Medium) | **100.0%** | 5 / 5 | 13 | 36.72s |
| **Kweichow Moutai (`600519`)** | Healthy Control | Accurate (Low) | **100.0%** | 5 / 5 | 34 | 23.44s |

---

## Project Structure

```text
FinAudit-Agent/
├── docker-compose.yml              # Containerized PostgreSQL, Qdrant, Redis & Full-Stack profile
├── pyproject.toml                  # Dependencies managed by uv
├── .env.example                    # Environment variable template
├── backend/
│   ├── Dockerfile                  # Production backend container image
│   └── app/
│       ├── main.py                 # FastAPI entry point, SSE /audit/stream & Redis cache
│       ├── core/
│       │   └── observability.py    # Langfuse v3 callbacks & local JSONL latency logger
│       ├── services/
│       │   └── tools.py            # SQL query, restricted Python sandbox, Hybrid+Rerank RAG
│       └── agents/
│           ├── state.py            # LangGraph AuditState TypedDict definition
│           └── graph.py            # Multi-agent nodes, conditional edges & calibrated prompts
├── frontend/
│   └── index.html                  # Lightweight interactive UI with live agent timeline
├── scripts/
│   ├── ingest_report.py            # Initial dual-track PDF parser & ingestion pipeline
│   └── enrich_balance_sheet.py     # Incremental balance-sheet & income-statement extractor
├── eval/
│   ├── golden_dataset.json         # Inquiry-letter blind test cases & retrieval benchmark
│   ├── run_retrieval_ablation.py   # Dense vs. Hybrid+Rerank ablation script
│   ├── run_e2e_eval.py             # End-to-end audit & LLM-as-a-Judge evaluation runner
│   └── eval_report.md              # Auto-generated benchmark report
└── data/
    ├── raw/                        # Annual report PDFs ({code}_{name}_{year}.pdf)
    └── ground_truth/               # Official stock exchange inquiry letter replies
```

---

## Quick Start

### 1. Clone & Configure Environment
```bash
git clone [https://github.com/](https://github.com/)<your-username>/FinAudit-Agent.git
cd FinAudit-Agent
cp .env.example .env
# Edit .env and fill in your LLM_API_KEY and EMBEDDING_API_KEY
```

### 2. Option A: Local Development Mode (Recommended)
```bash
uv sync
docker compose up -d
uv run python scripts/ingest_report.py
uv run python scripts/enrich_balance_sheet.py
uv run uvicorn backend.app.main:app --reload --reload-dir backend --port 8000
```

### 3. Option B: Full-Stack Docker Compose Mode
```bash
docker compose --profile full up -d --build
```
Open `http://127.0.0.1:8000` in your browser to select a company and run a live cross-period audit.

---

## Roadmap

- [x] **v0.1**: Dockerized PostgreSQL + Qdrant infrastructure, dual-track PDF ingestion, and LangGraph multi-agent CLI prototype.
- [x] **v0.2**: FastAPI SSE streaming backend and interactive web UI with live execution timeline.
- [x] **v0.3**: Incremental balance-sheet extraction (13 core metrics), two-stage Hybrid Search + BGE-Reranker, and Redis caching.
- [x] **v0.4**: Langfuse v3 observability, inquiry-letter blind benchmark dataset, retrieval ablation, and LLM-as-a-Judge evaluation pipeline.
- [x] **v1.0**: Production-ready Docker Compose full-stack packaging and calibrated risk-rating release.
- [ ] **v1.1 (Optional)**: LoRA fine-tuning of a lightweight open-source model (`Qwen2.5-7B-Instruct`) served via vLLM for domain query rewriting and financial entity extraction.

By Kavin