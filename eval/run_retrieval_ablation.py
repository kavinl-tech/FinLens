# eval/run_retrieval_ablation.py
import json
import time
from pathlib import Path
from qdrant_client import models

# 直接复用生产代码中的客户端与检索管线，保证评测真实性
from backend.app.services.tools import (
    qdrant,
    embed_client,
    COLLECTION_NAME,
    search_report_rag,
)
import os


def dense_only_baseline(query: str, company_code: str, fiscal_year: int, top_k: int = 5):
    """v0.1 基线：单一稠密向量检索（无关键词混合召回、无 Rerank）"""
    emb = embed_client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        input=[query],
    ).data[0].embedding

    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=emb,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(key="company_code", match=models.MatchValue(value=company_code)),
                models.FieldCondition(key="fiscal_year", match=models.MatchValue(value=fiscal_year)),
            ]
        ),
        limit=top_k,
    ).points

    return [
        {
            "fiscal_year": h.payload.get("fiscal_year"), # type: ignore
            "page_num": h.payload.get("page_num"), # type: ignore
            "text": h.payload.get("text", ""), # type: ignore
        }
        for h in hits
    ]


def score_hits(hits: list[dict], expected_keywords: list[str], min_match: int = 2) -> tuple[bool, float]:
    """计算单条查询是否命中（Hit@K）以及倒数排名（RR）"""
    for rank, h in enumerate(hits, start=1):
        text = h.get("text", "")
        matched_cnt = sum(1 for kw in expected_keywords if kw in text)
        if matched_cnt >= min(min_match, len(expected_keywords)):
            return True, round(1.0 / rank, 4)
    return False, 0.0


def run_ablation():
    dataset = json.loads(Path("eval/golden_dataset.json").read_text(encoding="utf-8"))
    cases = dataset["retrieval_cases"]

    methods = {
        "Baseline (Dense Vector Only)": dense_only_baseline,
        "v0.3 (Hybrid Dense+Lexical + Rerank)": search_report_rag,
    }

    summary = {}
    for method_name, search_fn in methods.items():
        hit_count = 0
        mrr_sum = 0.0
        latencies = []

        for case in cases:
            t0 = time.perf_counter()
            results = search_fn(
                query=case["query"],
                company_code=case["company_code"],
                fiscal_year=case["fiscal_year"],
                top_k=5,
            )
            latencies.append((time.perf_counter() - t0) * 1000)

            is_hit, rr = score_hits(results, case["expected_keywords"])
            if is_hit:
                hit_count += 1
            mrr_sum += rr

        total = len(cases)
        summary[method_name] = {
            "total_cases": total,
            "hit_at_5": round(hit_count / total * 100, 2),
            "mrr_at_5": round(mrr_sum / total, 4),
            "avg_latency_ms": round(sum(latencies) / total, 1),
        }

    out_file = Path("eval/retrieval_ablation_result.json")
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("📊 RAG 检索消融实验结果 (Baseline vs Hybrid + Rerank)")
    print("=" * 68)
    for name, metrics in summary.items():
        print(
            f"- {name:<38} | Hit@5: {metrics['hit_at_5']:>6.2f}% | "
            f"MRR@5: {metrics['mrr_at_5']:.4f} | Avg Latency: {metrics['avg_latency_ms']} ms"
        )
    print("=" * 68)


if __name__ == "__main__":
    run_ablation()