# backend/app/core/observability.py
import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler

load_dotenv()

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
TRACE_LOG_FILE = LOG_DIR / "audit_traces.jsonl"


def get_langfuse_callbacks() -> List[Any]:
    """初始化 Langfuse v3+ CallbackHandler；未配置 Key 或异常时静默降级，不阻塞主流程"""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []

    try:
        return [CallbackHandler()]
    except Exception:
        return []


def record_local_trace(record: Dict[str, Any]) -> None:
    """将每次审计的耗时、缓存命中、反思次数写入本地 JSONL，便于离线统计 P50/P95 延迟"""
    record["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with TRACE_LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")