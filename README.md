# FinAudit-Agent

**An Industrial-Grade Multi-Agent Financial Report Risk Screening & Cross-Period Anomaly Audit System**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-red.svg)](https://qdrant.tech/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL_16-336791.svg)](https://www.postgresql.org/)

## Overview

**FinAudit-Agent** is an automated financial auditing assistant designed to detect cross-period financial anomalies and disclosure inconsistencies across multi-year listed company annual reports (e.g., 2023–2025 A-share filings).

Unlike naive "chat-with-PDF" RAG demos that chunk financial tables into plain text—often resulting in arithmetic hallucinations and missed multi-year trends—FinAudit-Agent adopts a **Dual-Track Data Architecture (SQL + Vector RAG)** combined with a **LangGraph Multi-Agent Workflow** and an **Isolated Python Calculation Sandbox**. It cross-examines quantitative financial metrics against qualitative Management Discussion & Analysis (MD&A) narratives and outputs structured audit briefs with mandatory page-level citations.

---

## Key Features

- **Dual-Track Ingestion Pipeline (`SQL + Vector`)**:
  - **Structured Track (PostgreSQL)**: Extracts core accounting indicators (Revenue, Net Profit, Deducted Net Profit, Operating Cash Flow, Net Assets, Total Assets) from annual report tables via `pdfplumber`, preserving exact page numbers.
  - **Unstructured Track (Qdrant)**: Parses narrative sections (MD&A, risk disclosures) via `PyMuPDF` into metadata-tagged chunks (`company_code`, `fiscal_year`, `page_num`) for precision-filtered semantic search.
- **Zero Math Hallucination via Python Sandbox**:
  - Instead of relying on LLM mental math, the **Quant Agent** queries multi-year metrics from PostgreSQL and dynamically generates Python scripts executed inside a restricted sandbox (`safe_builtins`) to compute YoY growth rates, Operating Cash Flow-to-Net Profit ratios, and divergence flags.
- **Multi-Agent Collaboration with Self-Reflection (LangGraph)**:
  - **Quant Agent**: Computes cross-period financial ratios and generates targeted investigation queries based on detected anomalies.
  - **Text RAG Agent**: Retrieves management explanations from Qdrant filtered by company and fiscal year.
  - **Critic Auditor**: Cross-verifies quantitative anomalies against management commentary. If evidence gaps are detected, it triggers a bounded **Self-Reflection Loop** to issue follow-up retrieval queries.
  - **Report Agent**: Synthesizes a structured Markdown audit brief enforcing strict `[Year P#]` source citations and balanced risk ratings (preventing false positives on healthy companies).
- **Real-Time SSE Streaming & Interactive Web UI**:
  - Built on **FastAPI** (`astream` with `stream_mode="updates"`) to stream node-by-node execution progress, generated sandbox code, and rendered audit reports to the frontend in real time.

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
│ (pdfplumber + fitz)  │        │ 2. Text RAG Agent: Metadata-filtered Qdrant Search   │
└──────────┬───────────┘        │ 3. Critic Auditor: Cross-verify & Reflection Loop    │
     ┌─────┴──────┐             │ 4. Report Agent: Structured Brief + [Year P#] Cite   │
     ▼            ▼             └──────────────────────────────────────────────────────┘
[PostgreSQL]  [Qdrant]                       │                          │
(Financials)  (MD&A Chunks)                  ▼                          ▼
                                    [Python Sandbox]            [Redis Cache] 