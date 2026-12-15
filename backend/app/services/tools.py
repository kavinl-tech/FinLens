# backend/app/services/tools.py
import re
import requests
import os
import io
import contextlib
from typing import List, Dict, Any
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor
from openai import OpenAI
from qdrant_client import QdrantClient, models

load_dotenv()

qdrant = QdrantClient(url = os.getenv("QDRANT_URL"))
embed_client = OpenAI(
    api_key = os.getenv("EMBEDDING_API_KEY"),
    base_url = os.getenv("EMBEDDING_BASE_URL")
)
COLLECTION_NAME = "fin_reports"

def query_financial_metrics(company_code: str, years: List[int]) -> List[Dict[str, Any]]:
    """工具 1: 从PostgreSQL 查询指定公司多年度的结构化财务指标 """
    conn = psycopg2.connect(os.getenv("POSTGRES_DSN"))
    try:
        with conn.cursor(cursor_factory = RealDictCursor) as cur:
            cur.execute(
                """
                SELECT fiscal_year, metric_name, metric_value, raw_text, page_num
                FROM financial_metrics
                WHERE company_code = %s AND fiscal_year = ANY(%s)
                ORDER BY fiscal_year ASC, metric_name ASC;
                """,
                (company_code, years)
            )
            return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()

def run_python_sandbox(code: str, data_context: Dict[str, Any]) -> Dict[str, Any]:
    """
    工具 2:受限Python计算沙箱(MVP版，V2.0 可升级为Docker隔离容器)
    禁止文件读写、网络请求和系统命令，仅允许基础数学与统计计算
    """
    safe_builtins = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "len": len, "sorted": sorted, "dict": dict, "list": list,
        "set": set, "tuple": tuple, "bool": bool,
        "float": float, "int": int, "str": str,
        "zip": zip, "enumerate": enumerate, "range": range,
        "any": any, "all": all, "isinstance": isinstance, "type": type,
        "print": print,
        "Exception": Exception, "ValueError": ValueError,
        "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
    }

    local_env = {"data": data_context, "result": {}}
    stdout_buf = io.StringIO()

    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(
                code,
                {"__builtins__": safe_builtins, "__name__": "__main__"},
                local_env,
            )
        return {
            "success": True,
            "result": local_env.get("result"),
            "stdout": stdout_buf.getvalue()
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "result": {},  # 补上默认空字典，彻底避免 KeyError
            "stdout": stdout_buf.getvalue(),
        }

def _extract_keywords(query: str) -> List[str]:
    """提取金融审计高频精确关键词用于混合检索"""
    domain_terms = [
        "应收账款", "存货", "跌价准备", "减值", "毛利率", "现金流",
        "货币资金", "借款", "商誉", "客户", "供应商", "关联交易", "问询", "下滑", "亏损"
    ]

    matched = [t for t in domain_terms if t in query]
    # 补充切分出的较长中文词组
    tokens = [w for w in re.split(r"[\s,，。；;、]+", query) if len(w) >= 2]
    for t in tokens[:3]:
        if t not in matched:
            matched.append(t)
    return matched[:4]

def _rerank_candidates(query: str, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    """优先调用 Cross-Encoder Rerank API；未配置或失败时自动降级为混合加权打分"""
    if not candidates:
        return []

    rerank_url = os.getenv("RERANK_BASE_URL")
    rerank_key = os.getenv("RERANK_API_KEY")
    if rerank_url and rerank_key:
        try:
            resp = requests.post(
                rerank_url,
                headers = {"Authorization": f"Bearer {rerank_key}", "Content-Type": "application/json"},
                json = {
                    "model": os.getenv("RERANK_MODEL", "BAAI/bge-rerank-v2-m3"),
                    "query": query,
                    "documents": [c["text"] for c in candidates],
                    "top_n": top_k,
                },
                timeout = 8,
            )
            if resp.status_code == 200:
                results = resp.json().get("results", [])
                reranked = []
                for r in results:
                    item = candidates[r["index"]].copy()
                    item["rerank_score"] = round(float(r["relevance_score"]), 4)
                    reranked.append(item)
                return reranked
        except Exception:
            pass # 网络超时或未开通时平滑降级

    # 降级策略：稠密相似度 + 关键词命中加权 （Hybrid Fusion)
    keywords = _extract_keywords(query)
    for c in candidates:
        kw_hits = sum(1 for kw in keywords if kw in c["text"])
        c["rerank_score"] = round(c.get("score", 0.5) + 0.08 * kw_hits, 4)

    candidates.sort(key = lambda x: x["rerank_score"], reverse = True)
    return candidates[:top_k]
        

def search_report_rag(
    query: str, company_code: str, fiscal_year: int | None = None, top_k: int = 5
) -> List[Dict[str, Any]]:
    """工具 3（v0.3 升级版）：稠密向量 + 关键词混合召回 + Rerank 精排"""
    emb = embed_client.embeddings.create(
        model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        input = [query],
    ).data[0].embedding

    base_conditions = [
        models.FieldCondition(
            key="company_code", match=models.MatchValue(value=company_code)
        )
    ]
    if fiscal_year is not None:
        base_conditions.append(
            models.FieldCondition(
                key="fiscal_year", match=models.MatchValue(value=fiscal_year)
            )
        )

    # 稠密向量召回（扩大召回池至top_k * 3)
    dense_hits = qdrant.query_points(
        collection_name = COLLECTION_NAME,
        query=emb,
        query_filter=models.Filter(must=base_conditions), # type: ignore
        limit = top_k * 3,
    ).points

    candidates_map: Dict[tuple, Dict[str, Any]] = {}
    for h in dense_hits:
        key = (h.payload.get("fiscal_year"), h.payload.get("page_num"), h.payload.get("text", "")[:40]) # type: ignore
        candidates_map[key] = {
            "fiscal_year": h.payload.get("fiscal_year"), # type: ignore
            "page_num":  h.payload.get("page_num"), # type: ignore
            "score": round(h.score, 4),
            "text": h.payload.get("text", "") # type: ignore
        }

    # 2. 关键词精确补召回（解决专有名词如“应收账款”“存货跌价”向量漏召）
    keywords = _extract_keywords(query)
    if keywords:
        keyword_should = [
            models.FieldCondition(key = "text", match = models.MatchText(text = kw))
            for kw in keywords
        ]
        lexical_records, _ = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(must=base_conditions, should=keyword_should), # type: ignore
            limit=top_k * 2,
            with_payload=True,
            with_vectors=False,
        )
        for rec in lexical_records:
            key = (rec.payload.get("fiscal_year"), rec.payload.get("page_num"), rec.payload.get("text", "")[:40]) # type: ignore
            if key not in candidates_map:
                candidates_map[key] = {
                    "fiscal_year": rec.payload.get("fiscal_year"), # type: ignore
                    "page_num": rec.payload.get("page_num"), # type: ignore
                    "score": 0.65,  # 关键词精确命中基础分
                    "text": rec.payload.get("text", ""), # type: ignore
                }
    # 3. Cross-Encoder / 混合打分精排
    return _rerank_candidates(query, list(candidates_map.values()), top_k=top_k)


if __name__ == "__main__":
    # 快速自测 3 个工具是否连通（以明微电子 688699 为例）
    print("---1. 测试 PostgreSQL 查数---")
    rows = query_financial_metrics("688699", [2023, 2024, 2025])
    print(f"查到{len(rows)} 条财务指标，前三条：", rows[:3])

    print("\n--- 2. 测试 Qdrant 带页码检索 ---")
    chunks = search_report_rag("经营活动现金流变动原因及应收账款情况", "688699", 2025, top_k=2)
    for c in chunks:
        print(f"[{c['fiscal_year']}年 P{c['page_num']}] (score = {c['score']}): {c['text'][:80]}...")