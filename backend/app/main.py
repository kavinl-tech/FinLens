# backend/app/main.py
import os
import json
import time
import hashlib
from pathlib import Path
from typing import List
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor
import redis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

from backend.app.agents.graph import audit_graph
from backend.app.agents.state import AuditState
from backend.app.core.observability import get_langfuse_callbacks, record_local_trace

load_dotenv()

app = FastAPI(title="FinAudit-Agent API", version="0.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = Path("frontend/index.html")
CACHE_TTL_SECONDS = 86400  # 审计结果默认缓存 24 小时

# 初始化 Redis 客户端（带容错降级）
try:
    redis_client = redis.Redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        decode_responses=True,
        socket_connect_timeout=2,
    )
except Exception:
    redis_client = None


class AuditRequest(BaseModel):
    company_code: str
    company_name: str
    years: List[int] = [2023, 2024, 2025]
    user_query: str = "请全面排查该公司近三年营收、利润、现金流及资产质量的异常波动风险"
    force_refresh: bool = False


def _build_cache_key(req: AuditRequest) -> str:
    raw = f"{req.company_code}:{sorted(req.years)}:{req.user_query.strip()}"
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()
    return f"finaudit:report:v4:{digest}"


@app.get("/")
async def serve_frontend():
    """托管 Web 交互界面"""
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return {"message": "FinAudit-Agent API is running. Visit /docs for Swagger UI."}


@app.get("/health")
async def health_check():
    redis_ok = False
    if redis_client:
        try:
            redis_ok = bool(redis_client.ping())
        except Exception:
            redis_ok = False
    return {
        "status": "ok",
        "service": "FinAudit-Agent",
        "version": "0.4.0",
        "redis_connected": redis_ok,
    }


@app.get("/companies")
async def list_companies():
    """动态查询 PostgreSQL 中已入库的上市公司及可用年份"""
    conn = psycopg2.connect(os.getenv("POSTGRES_DSN"))
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT
                    company_code,
                    company_name,
                    ARRAY_AGG(DISTINCT fiscal_year ORDER BY fiscal_year) AS years,
                    COUNT(*) AS metrics_count
                FROM financial_metrics
                GROUP BY company_code, company_name
                ORDER BY company_code;
            """)
            return {"companies": [dict(row) for row in cur.fetchall()]}
    finally:
        conn.close()


@app.post("/audit/stream")
async def audit_stream(req: AuditRequest):
    """SSE 实时推送 Multi-Agent 审计进度与最终报告（支持 Redis 缓存与 Langfuse 追踪）"""

    async def event_generator():
        def format_sse(payload: dict) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        start_ts = time.perf_counter()
        cache_key = _build_cache_key(req)

        # 1. 优先尝试读取 Redis 缓存（非强制刷新时）
        if redis_client and not req.force_refresh:
            try:
                cached_raw = redis_client.get(cache_key)
                if cached_raw:
                    cached_data = json.loads(cached_raw)
                    yield format_sse({
                        "type": "status",
                        "node": "cache_hit",
                        "title": "⚡ 命中 Redis 审计缓存（0 Token 消耗 / 毫秒级响应）",
                        "detail": f"目标：{req.company_name}（{req.company_code}） | 如需重新分析可传 force_refresh=true",
                    })
                    for step in cached_data.get("steps", []):
                        yield format_sse(step)
                    yield format_sse({
                        "type": "report",
                        "node": "report_agent",
                        "content": cached_data.get("report", ""),
                    })
                    record_local_trace({
                        "company_code": req.company_code,
                        "company_name": req.company_name,
                        "cache_hit": True,
                        "latency_ms": round((time.perf_counter() - start_ts) * 1000, 2),
                    })
                    yield format_sse({"type": "done"})
                    return
            except Exception:
                pass  # 缓存读取异常时自动降级走实时推理

        # 2. 未命中缓存，启动实时 Multi-Agent 推理
        init_state: AuditState = {
            "company_code": req.company_code,
            "company_name": req.company_name,
            "years": req.years,
            "user_query": req.user_query,
            "raw_metrics": [],
            "sandbox_code": "",
            "quant_summary": "",
            "rag_queries": [],
            "text_evidences": [],
            "critic_notes": "",
            "need_more_info": False,
            "retry_count": 0,
            "final_report": "",
        }

        yield format_sse({
            "type": "status",
            "node": "start",
            "title": "🚀 启动 Multi-Agent 审计任务",
            "detail": f"目标：{req.company_name}（{req.company_code}） | 年度：{req.years}",
        })

        recorded_steps = []
        final_report_text = ""

        # 配置 Langfuse v3+ 回调与运行元数据
        callbacks = get_langfuse_callbacks()
        run_config = {
            "callbacks": callbacks,
            "run_name": f"audit-{req.company_code}",
            "metadata": {
                "company_code": req.company_code,
                "company_name": req.company_name,
                "years": req.years,
            },
        }

        try:
            async for event in audit_graph.astream(init_state, config=run_config, stream_mode="updates"): # type: ignore
                for node_name, output in event.items():
                    if node_name == "quant_agent":
                        step_msg = {
                            "type": "step",
                            "node": "quant_agent",
                            "title": "📊 Quant Agent 完成财务查数与沙箱计算",
                            "detail": f"已生成 {len(output.get('rag_queries', []))} 个定向核查问题：{output.get('rag_queries', [])}",
                            "sandbox_code": output.get("sandbox_code", ""),
                        }
                        recorded_steps.append(step_msg)
                        yield format_sse(step_msg)
                    elif node_name == "text_rag_agent":
                        evidences = output.get("text_evidences", [])
                        pages = sorted(list({f"{e.get('fiscal_year', '?')}年P{e.get('page_num', '?')}" for e in evidences}))
                        step_msg = {
                            "type": "step",
                            "node": "text_rag_agent",
                            "title": f"📚 Text RAG Agent 召回 {len(evidences)} 条年报原文证据",
                            "detail": f"命中溯源页码：{', '.join(pages)}",
                        }
                        recorded_steps.append(step_msg)
                        yield format_sse(step_msg)
                    elif node_name == "critic_auditor":
                        need_more = output.get("need_more_info", False)
                        if need_more:
                            step_msg = {
                                "type": "step",
                                "node": "critic_auditor",
                                "title": "🔄 Critic Auditor 触发反思回环",
                                "detail": f"发现证据缺口，正在补充检索：{output.get('rag_queries', [])}",
                            }
                        else:
                            step_msg = {
                                "type": "step",
                                "node": "critic_auditor",
                                "title": "✅ Critic Auditor 交叉核验通过",
                                "detail": "数据与管理层解释核对完毕，正在生成最终排雷简报...",
                            }
                        recorded_steps.append(step_msg)
                        yield format_sse(step_msg)
                    elif node_name == "report_agent":
                        final_report_text = output.get("final_report", "")
                        yield format_sse({
                            "type": "report",
                            "node": "report_agent",
                            "content": final_report_text,
                        })

            # 3. 将完整结果写入 Redis 缓存
            if redis_client and final_report_text:
                try:
                    redis_client.setex(
                        cache_key,
                        CACHE_TTL_SECONDS,
                        json.dumps({"steps": recorded_steps, "report": final_report_text}, ensure_ascii=False),
                    )
                except Exception:
                    pass

            # 4. 记录本地性能追踪日志
            record_local_trace({
                "company_code": req.company_code,
                "company_name": req.company_name,
                "cache_hit": False,
                "steps_count": len(recorded_steps),
                "latency_ms": round((time.perf_counter() - start_ts) * 1000, 2),
            })

            yield format_sse({"type": "done"})
        except Exception as e:
            record_local_trace({
                "company_code": req.company_code,
                "company_name": req.company_name,
                "cache_hit": False,
                "error": str(e),
                "latency_ms": round((time.perf_counter() - start_ts) * 1000, 2),
            })
            yield format_sse({"type": "error", "detail": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )