# backend/app/agents/state.py
import operator
from typing import TypedDict, Annotated, List, Dict, Any

class AuditState(TypedDict):
    company_code: str
    company_name: str
    years: List[int]
    user_query: str


    # Quant Agent 产物
    raw_metrics: List[Dict[str, Any]]
    sandbox_code: str
    quant_summary: str

    # Text RAG Agent 产物 （使用 operator.add 支持反思循环时增量追加证据）
    rag_queries: List[str]
    text_evidences: Annotated[List[Dict[str, Any]], operator.add]

    # Critics Auditor反思控制
    critic_notes: str
    need_more_info: bool
    retry_count: int

    # Report Agent 最终产物
    final_report: str