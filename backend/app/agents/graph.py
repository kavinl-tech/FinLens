# backend/app/agents/graph.py
import os 
import re
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI 
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from backend.app.agents.state import AuditState
from backend.app.services.tools import (
    query_financial_metrics,
    run_python_sandbox,
    search_report_rag
)

load_dotenv()

llm = ChatOpenAI(
    model = os.getenv("LLM_MODEL","deepseek-chat"),
    api_key = os.getenv("LLM_API_KEY"), # type: ignore
    base_url = os.getenv("LLM_BASE_URL"),
    temperature = 0.1 
)

def _strip_code_fence(text: str) -> str:
    """去除LLM输出的```python 或 ```json 包裹"""
    text = text.strip()
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text 

# ==========================================
# 节点 1：Quant Agent（查库 + Python 沙箱计算）
# ==========================================
def quant_agent_node(state: AuditState) -> dict:
    print(f"\n📊 [Quant Agent] 正在查询 {state['company_name']}({state['company_code']}) {state['years']} 财务数据...")
    metrics = query_financial_metrics(state['company_code'], state['years'])

    # 让LLM编写Python脚本在沙箱中精确计算，避免大模型心算幻觉
    code_prompt = f"""你是一位财务量化分析专家，请编写一段纯Python代码， 对变量`data`(一个list[dict], 每项含fiscal_year, metric_name. metric_value, page_num)进行跨年度财务异动计算。

要求：
1. 不要导入任何第三方库(仅可使用内置函数)
2. 按指标整理各年度，计算相邻年度的同比增速(%)
3. 如果存在经营现金流与净利润/扣非净利润，计算“净现比 = 经营现金流 / 净利润”，检查是否出现“增收不增利”、“现金流与利润背离”或“剧烈下滑(>30%)”。
4. 将计算结果与异动标记通过 `print()` 清晰打印出来，同时把核心汇总字典赋值给变量 `result`。
5. 只输出可执行的 Python 代码，不要解释。

数据示例（前5条）：
{json.dumps(metrics[:5], ensure_ascii=False)}
"""
    code_resp = llm.invoke([HumanMessage(content = code_prompt)]).content
    code = _strip_code_fence(code_resp) # type: ignore

    sandbox_out = run_python_sandbox(code, metrics) # type: ignore
    if not sandbox_out["success"]:
        print(f"⚠️ [Quant Agent] 沙箱执行出错，降级直接输出原始指标: {sandbox_out['error']}")
        quant_summary = f"沙箱计算异常({sandbox_out['error']})，原始指标如下：\n{json.dumps(metrics, ensure_ascii=False)}"
    else:
        print("✅ [Quant Agent] Python 沙箱计算成功！")
        quant_summary = (
            f"【Python 沙箱精确计算结果】\n{sandbox_out.get('stdout', '')}\n"
            f"结构化结果: {json.dumps(sandbox_out.get('result', {}), ensure_ascii=False)}"
        )

    # 根据计算出的异动，生成3个针对性的年报文字检索问题
    query_prompt = f"""基于以下 {state['company_name']} 的财务量化异动结果，生成 3 个最需要去年度报告“管理层讨论与分析”中核查的中文检索问题（聚焦异动原因、现金流、应收账款、存货或主营业务变化）。
严格返回 JSON 字符串数组，例如：["问题1", "问题2", "问题3"]。

量化结果：
{quant_summary[:2500]} """  # type: ignore 
    q_resp = llm.invoke([HumanMessage(content = query_prompt)]).content
    try:
        rag_queries = json.load(_strip_code_fence(q_resp)) # type: ignore
        if not isinstance(rag_queries, list):
            rag_queries = [f"{state['company_name']} 营业收入 净利润 现金流变动原因"]
    except Exception:
        rag_queries = [
            "营业收入和净利润变动原因分析",
            "经营活动产生的现金流量净额变动原因",
            "应收账款和存货变动及减值风险",
        ]

        print(f"🔎 [Quant Agent] 已生成定向核查问题: {rag_queries}")
    return {
        "raw_metrics":  metrics,
        "sandbox_code": code,
        "quant_summary": quant_summary, # type: ignore
        "rag_queries": rag_queries
    }

# ==========================================
# 节点 2：Text RAG Agent（带页码溯源检索）
# ==========================================  
def text_rag_agent_node(state: AuditState) -> dict:
    queries = state.get("rag_queries", [])
    latest_year = max(state["years"])
    print(f"\n 📚 [Text RAG Agent] 正在检索 {state['company_name']} 年报原文 (共 {len(queries)} 个查询) ...")

    new_evidences = []
    seen_keys = set()
    for q in queries:
        # 优先检索最近一年年报，同时允许跨年检索
        hits = search_report_rag(
            query = q,
            company_code = state["company_code"],
            fiscal_year =latest_year,
            top_k = 3,
        )
        for h in hits:
            dedup_k = (h["fiscal_year"], h["page_num"], h["text"][:40])
            if dedup_k not in seen_keys:
                seen_keys.add(dedup_k)
                h["matched_query"] = q
                new_evidences.append(h)

    print(f"✅️ [Text RAG Agent] 本轮召回 {len(new_evidences)} 条带页码证据")
    return {"text_evidences": new_evidences}

# ==========================================
# 节点 3：Critic Auditor（交叉核验 + 反思决策）
# ==========================================
def critic_auditor_node(state: AuditState) -> dict:
    retry_count = state.get("retry_count", 0)
    print(f"\n 👩‍🔬 [Critic Auditor] 正在交叉比对数据与管理层解释 (当前第 {retry_count + 1} 轮核查) ...")

    evidences_str = "\n".join(
        [
            f"- [{e['fiscal_year']}年 P{e['page_num']}] (查询:{e['matched_query']}): {e['text'][:350]}"
            for e in state.get("text_evidences", [])[:12]
        ]
    ) 

    critic_prompt = f"""你是一位极其严谨的 A 股资深财务审计师。请交叉比对以下【量化计算结果】与【年报文字证据】：
1. 识别核心排雷点：如增收不增利、现金流与利润背离、业绩大幅波动、管理层解释是否避重就轻或与数据矛盾。
2. 判断当前证据是否足以撰写高质量排雷报告。如果缺少关键维度的管理层解释（例如应收账款、存货跌价、主要客户变化等），且当前还可以补充检索，请提出 2 个更精准的补充检索词。

请严格按以下 JSON 格式返回（不要输出多余文字）：
{{
  "critic_notes": "你的核心审计发现、矛盾点及风险判断摘要",
  "need_more_info": true 或 false,
  "follow_up_queries": ["补充检索词1", "补充检索词2"]
}}

【量化计算结果】：
{state['quant_summary'][:2500]}

【已召回的年报文字证据】：
{evidences_str}
"""
    resp = llm.invoke([HumanMessage(content = critic_prompt)]).content
    try:
        parsed = json.loads(_strip_code_fence(resp)) # type: ignore
        critic_notes = parsed.get("critic_notes", resp)
        need_more = bool(parsed.get("need_more_info", False))
        follow_ups = parsed.get("follow_up_queries", [])
    except Exception:
        critic_notes = resp
        need_more = False
        follow_ups = []

    # 强制上限控制，防止Agent陷入死循环（面试常考点）
    if retry_count >= 1:
        need_more = False

    if need_more and follow_ups:
        print(f"🔄 [Critic Auditor] 发现证据缺口，触发反思回环，补充检索: {follow_ups}")
        return {
            "critic_notes": critic_notes,
            "need_more_info": True,
            "rag_queries": follow_ups,
            "retry_count": retry_count + 1,
        }

    print("✅️ [Critic Auditor] 证据核查通过，进入报告生成阶段。")
    return {
        "critic_notes": critic_notes,
        "need_more_info": False,
        "retry_count": retry_count, 
    }

def route_after_critic(state: AuditState) -> str:
    """条件路由：决定回到 Text RAG 补查，还是直接生成最终报告"""
    if state.get("need_more_info", False):
        return "text_rag_agent"
    return "report_agent"

# ==========================================
# 节点 4：Report Agent（生成带页码溯源报告）
# ==========================================
def report_agent_node(state: AuditState) -> dict:
    print(f"\n📝 [Report Agent] 正在撰写 {state['company_name']} 财报排雷审计简报...")

    evidences_str = "\n".join(
        [
            f"- [{e['fiscal_year']}年 P{e['page_num']}]: {e['text'][:400]}"
            for e in state.get("text_evidences", [])[:15]
        ]
    )

    report_prompt = f"""你是一位专业投研与财务审计负责人，请基于以下经过 Python 沙箱验证的财务数据和带页码的年报原文，撰写一份专业的《{state['company_name']}（{state['company_code']}）跨期财务异动与排雷审计简报》。

强制规范（违反将判定为不合格）：
1. **零数学幻觉**：报告中所有财务数字和同比增速必须严格来自【量化计算结果】或【年报原文证据】，严禁编造数字。
2. **强制页码溯源**：每一条引用管理层说辞或年报事实的论述后，必须标注来源，格式如 `[2025年报 P29]`。
3. **客观分级与防误报标尺（严格执行）**：
   - **低风险**：主营盈利能力强（如高毛利率、高净资产收益率）、经营现金流净额长期充沛且与净利润匹配、无应收账款/存货/有息负债畸高或会计舞弊迹象；即使受宏观周期影响出现小幅营收或利润波动，也应客观定级为**低风险**，并在核心结论中首先肯定其财务稳健性与现金流质量。
   - **中风险**：出现单一维度的结构性背离或潜在隐患（如营收放缓但应收账款/存货激增、依赖一次性费用节约撑起利润、客户高度集中等），需重点追问但尚未构成重大财务危机。
   - **高风险**：出现多重严重财务恶化或舞弊高危信号（如连续亏损且现金流持续大额为负、存贷双高、大额商誉减值风险、或管理层解释与财务数据严重矛盾）。

报告结构（Markdown）：
## 1. 综合风险评级与核心结论（明确给出 高风险 / 中风险 / 低风险 评级）
## 2. 跨年度核心财务指标对比表（Markdown 表格，含同比变化）
## 3. 重点财务异动与排雷分析（结合沙箱数据与管理层解释，逐条分析是否合理或存疑）
## 4. 建议重点追问/后续核查清单（模拟交易所问询函视角，列出 2-3 个最值得追问管理层的问题）

---
【用户关注点】：{state['user_query']}
【量化计算结果】：
{state['quant_summary']}

【审计师核查笔记】：
{state['critic_notes']} 

【年报原文证据】： 
{evidences_str}
"""
    report = llm.invoke([
        SystemMessage(content = "你是严谨的上市公司财务排雷审计专家，重视数据准确性与原文溯源。"),
        HumanMessage(content=report_prompt),
    ]).content

    return {"final_report": report}

# ==========================================
# 构建并编译 LangGraph
# ==========================================
def build_audit_graph():
    builder = StateGraph(AuditState)

    builder.add_node("quant_agent", quant_agent_node)
    builder.add_node("text_rag_agent", text_rag_agent_node)
    builder.add_node("critic_auditor", critic_auditor_node)
    builder.add_node("report_agent", report_agent_node)

    builder.add_edge(START, "quant_agent")
    builder.add_edge("quant_agent", "text_rag_agent")
    builder.add_edge("text_rag_agent", "critic_auditor")
    builder.add_conditional_edges(
        "critic_auditor",
        route_after_critic,
        {
            "text_rag_agent": "text_rag_agent",
            "report_agent": "report_agent",
        }
    )
    builder.add_edge("report_agent",END)

    return builder.compile()

audit_graph = build_audit_graph()

if __name__ == "__main__":
    # 首次实测：明微电子 (688699) 2023-2025 跨期排雷审计
    init_state: AuditState = {
        "company_code": "688699",
        "company_name": "明微电子",
        "years": [2023, 2024, 2025],
        "user_query": "请全面排查该公司近三年营收、利润、现金流及资产质量的异常波动风险",
        "raw_metrics": [],
        "sandbox_code": "",
        "quant_summary": "",
        "rag_queries": [],
        "text_evidences": [],
        "critic_notes": "", # type: ignore
        "need_more_info": False,
        "retry_count": 0,
        "final_report": "",
    }

    result = audit_graph.invoke(init_state)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok =  True)
    out_path = out_dir / "688699_明微电子_audit_report.md"
    out_path.write_text(result['final_report'], encoding = "utf-8")

    print("\n" + "=" * 60)
    print(f"🎉 审计报告已生成并保存至: {out_path}")
    print("=" * 60)
    print(result["final_report"][:1200] + "\n...\n（完整内容请打开 Markdown 文件查看）")
