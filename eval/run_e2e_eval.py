# eval/run_e2e_eval.py
import os
import re
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from backend.app.agents.graph import audit_graph
from backend.app.agents.state import AuditState

load_dotenv()

judge_llm = ChatOpenAI(
    api_key=os.getenv("LLM_API_KEY"), # type: ignore
    base_url=os.getenv("LLM_BASE_URL"),
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    temperature=0.0,
)


def evaluate_single_report(case: dict, report_md: str, quant_summary: str, evidences: list) -> dict:
    """使用 LLM-as-a-Judge 对照交易所问询函 Ground Truth 评分"""
    citations = re.findall(r"\[\d{4}年报?\s*P\d+\]", report_md)

    # 检查综合风险评级是否落在预期区间
    level_matched = any(lvl in report_md[:600] for lvl in case["expected_risk_levels"])

    gt_text = "\n".join([f"{i+1}. {item}" for i, item in enumerate(case["inquiry_letter_ground_truth"])])
    ev_snippets = "\n".join(
        [f"[{e.get('fiscal_year')}年 P{e.get('page_num')}] {e.get('text', '')[:400]}" for e in evidences[:15]]
    )
    judge_prompt = f"""你是一位严谨的金融 AI 评测专家（LLM-as-a-Judge）。请根据以下真实标准答案（监管问询函核心要点）与原始证据，对生成的审计报告打分。

【测试标的】：{case['company_name']}（{case['company_code']}）
【监管问询函 / 专家标准要点（共 {len(case['inquiry_letter_ground_truth'])} 条）】：
{gt_text}

【沙箱量化基准】：
{quant_summary[:1200]}

【召回原文摘要】：
{ev_snippets}

【待评测审计报告】：
{report_md}

请严格按以下 JSON 格式输出评分（不要输出多余解释）：
{{
  "matched_gt_count": 命中标准要点的整数个数（0 到 {len(case['inquiry_letter_ground_truth'])}）,
  "faithfulness_score": 忠实度打分（1到5的整数，5分表示所有数字与页码引用均忠于输入证据、无任何幻觉编造）,
  "judge_reason": "一句话总结命中情况与幻觉检查结果"
}}
"""
    raw = judge_llm.invoke([HumanMessage(content=judge_prompt)]).content
    match = re.search(r"\{[\s\S]*\}", raw) # type: ignore
    parsed = json.loads(match.group(0)) if match else {"matched_gt_count": 0, "faithfulness_score": 3, "judge_reason": "解析失败"}

    total_gt = len(case["inquiry_letter_ground_truth"])
    recall_pct = round(min(parsed["matched_gt_count"], total_gt) / total_gt * 100, 2)

    return {
        "company_code": case["company_code"],
        "company_name": case["company_name"],
        "is_healthy_control": case["is_healthy_control"],
        "risk_level_accurate": level_matched,
        "risk_recall_pct": recall_pct,
        "faithfulness_score": parsed["faithfulness_score"],
        "citation_count": len(citations),
        "judge_reason": parsed["judge_reason"],
    }


def run_e2e_benchmark():
    dataset = json.loads(Path("eval/golden_dataset.json").read_text(encoding="utf-8"))
    e2e_cases = dataset["e2e_audit_cases"]

    results = []
    for case in e2e_cases:
        print(f"\n🧪 正在评测端到端排雷能力: {case['company_name']} ({case['company_code']}) ...")
        t0 = time.perf_counter()
        init_state: AuditState = {
            "company_code": case["company_code"],
            "company_name": case["company_name"],
            "years": case["years"],
            "user_query": "请全面排查该公司近三年营收、利润、现金流及资产质量的异常波动风险",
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
        final_state = audit_graph.invoke(init_state)
        elapsed_sec = round(time.perf_counter() - t0, 2)

        metrics = evaluate_single_report(
            case=case,
            report_md=final_state["final_report"],
            quant_summary=final_state["quant_summary"],
            evidences=final_state["text_evidences"],
        )
        metrics["latency_sec"] = elapsed_sec
        metrics["reflection_retries"] = final_state.get("retry_count", 0)
        results.append(metrics)
        print(f"✅ 完成 {case['company_name']}: Risk Recall={metrics['risk_recall_pct']}%, Faithfulness={metrics['faithfulness_score']}/5, Citations={metrics['citation_count']}")

    # 生成 Markdown 评测报告
    ablation_path = Path("eval/retrieval_ablation_result.json")
    ablation_md = ""
    if ablation_path.exists():
        ab_data = json.loads(ablation_path.read_text(encoding="utf-8"))
        rows = "\n".join(
            [f"| {k} | {v['hit_at_5']}% | {v['mrr_at_5']} | {v['avg_latency_ms']} ms |" for k, v in ab_data.items()]
        )
        ablation_md = f"""## 1. 检索管线消融实验（Retrieval Ablation）

| 检索方案 | Hit@5 命中率 | MRR@5 排序指标 | 平均检索延迟 |
| :--- | :---: | :---: | :---: |
{rows}
"""

    e2e_rows = "\n".join(
        [
            f"| {r['company_name']} (`{r['company_code']}`) | {'稳健对照组' if r['is_healthy_control'] else '异动排雷组'} | "
            f"{'✅ 准确' if r['risk_level_accurate'] else '❌ 偏差'} | **{r['risk_recall_pct']}%** | "
            f"{r['faithfulness_score']} / 5 | {r['citation_count']} 处 | {r['latency_sec']}s |"
            for r in results
        ]
    )

    avg_recall = round(sum(r["risk_recall_pct"] for r in results) / len(results), 2)
    avg_faith = round(sum(r["faithfulness_score"] for r in results) / len(results), 2)
    fp_cases = [r for r in results if r["is_healthy_control"]]
    fp_rate = round(sum(0 if r["risk_level_accurate"] else 1 for r in fp_cases) / max(len(fp_cases), 1) * 100, 1)

    report_content = f"""# FinAudit-Agent 自动化评测报告（Benchmark v0.4）

> **评测基准**：基于巨潮资讯网 A 股 2023–2025 年报及交易所官方《年报信息披露监管问询函》构建盲测集。

{ablation_md}
## 2. 端到端 Multi-Agent 排雷评测（盲测问询函 Ground Truth）

- **平均核心风险点召回率（Risk Recall）**：`{avg_recall}%`
- **平均回答忠实度（Faithfulness, LLM-as-a-Judge）**：`{avg_faith} / 5.0`
- **健康对照组误报率（False Positive Rate）**：`{fp_rate}%`

| 上市公司 | 样本类型 | 风险评级准确性 | 问询函要点召回率 | 忠实度 | 页码溯源标注数 | 端到端耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{e2e_rows}

### 评测明细与归因摘要
""" + "\n".join([f"- **{r['company_name']}**：{r['judge_reason']}" for r in results])

    Path("eval/eval_report.md").write_text(report_content, encoding="utf-8")
    print("\n🎉 完整评测报告已生成至: eval/eval_report.md")


if __name__ == "__main__":
    run_e2e_benchmark()