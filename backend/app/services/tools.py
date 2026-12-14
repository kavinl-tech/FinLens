# backend/app/services/tools.py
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
    
def search_report_rag(
    query: str, company_code: str, fiscal_year: int | None = None, top_k: int = 5
) -> List[Dict[str, Any]]:
    """工具 3：带元数据过滤的 Qdrant 语义检索，强制返回页码用于溯源"""
    emb = embed_client.embeddings.create(
        model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        input = [query],
    ).data[0].embedding

    must_conditions = [
        models.FieldCondition(
            key="company_code", match=models.MatchValue(value=company_code)
        )
    ]
    if fiscal_year is not None:
        must_conditions.append(
            models.FieldCondition(
                key="fiscal_year", match=models.MatchValue(value=fiscal_year)
            )
        )

    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=emb,
        query_filter=models.Filter(must=must_conditions), # type: ignore
        limit=top_k,
    ).points

    
    return [
        {
            "fiscal_year": h.payload.get("fiscal_year"), # type: ignore
            "page_num": h.payload.get("page_num"), # type: ignore
            "score": round(h.score, 4),
            "text": h.payload.get("text"), # type: ignore
        }
        for h in hits
    ]


if __name__ == "__main__":
    # 快速自测 3 个工具是否连通（以明微电子 688699 为例）
    print("---1. 测试 PostgreSQL 查数---")
    rows = query_financial_metrics("688699", [2023, 2024, 2025])
    print(f"查到{len(rows)} 条财务指标，前三条：", rows[:3])

    print("\n--- 2. 测试 Qdrant 带页码检索 ---")
    chunks = search_report_rag("经营活动现金流变动原因及应收账款情况", "688699", 2025, top_k=2)
    for c in chunks:
        print(f"[{c['fiscal_year']}年 P{c['page_num']}] (score = {c['score']}): {c['text'][:80]}...")