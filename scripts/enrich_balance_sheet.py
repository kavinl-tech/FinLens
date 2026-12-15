# scripts/enrich_balance_sheet.py
import os 
import re
import glob
from pathlib import Path
from dotenv import load_dotenv
import psycopg2
import pdfplumber

load_dotenv()

pg_conn = psycopg2.connect(os.getenv("POSTGRES_DSN"))
pg_conn.autocommit = True

# 精确匹配的财务科目映射（清理序号和空格后的标准科目名 -> 入库统一名称）
EXACT_TARGETS = {
    "货币资金": "货币资金",
    "应收账款": "应收账款",
    "存货": "存货",
    "商誉": "商誉",
    "短期借款": "短期借款",
    "长期借款": "长期借款",
    "营业成本": "营业成本",
}

def clean_label(raw: str) -> str:
    """去除科目名称中的空格、换行、括号说明及前缀编号（如 '减：'、'其中：'）"""
    if not raw:
        return ""
    s = re.sub(r"\s+", "", str(raw))
    s = re.sub(r"^(其中：|加：|减：)", "", s)
    return s

def parse_amount(cell: str):
    """解析财务报表金额，过滤掉 '七、5' 这类附注编号"""
    if not cell:
        return None
    s = str(cell).strip()
    # 附注列通常包含中文顿号或汉字（如 '七、1'、'附注五'），直接跳过
    if re.search(r"[\u4e00-\u9fa5、]", s):
        return None
    cleaned = re.sub(r"[,\s￥¥元]", "", s)
    if cleaned in ("", "-","--", "-", "不适用"):
        return None
    if re.fullmatch(r"-?\d+(\.\d+)?", cleaned):
        return float(cleaned)
    return None

def extract_statement_metrics(pdf_path: str, company_code: str, company_name: str, year: int):
    extracted = {}

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        # 合并财务报表通常位于年报中部（第 50 页至第 160 页之间）
        start_idx = min(45, total_pages)
        end_idx = min(170, total_pages)

        for idx in range(start_idx, end_idx):
            page = pdf.pages[idx]
            text = page.extract_text() or ""
            # 快速跳过非核心报表页，大幅提升解析速度
            if not any(k in text for k in ("合并资产负债表", "合并利润表", "流动资产：", "营业总成本")):
                continue

            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    if not row or len(row) < 2 or not row[0]:
                        continue
                    label = clean_label(row[0])
                    if label not in EXACT_TARGETS:
                        continue

                    metric_key = EXACT_TARGETS[label]
                    if metric_key in extracted:
                        continue

                    # 跳过第 0 列（科目名）和可能的附注列，取第一个合法数字作为本期末/本期金额
                    for col in row[1:4]:
                        val = parse_amount(col) # type: ignore
                        if val is not None:
                            extracted[metric_key] = (val, str(col).strip(), idx + 1)
                            break

            if len(extracted) == len(EXACT_TARGETS):
                break

    with pg_conn.cursor() as cur:
        for metric_name, (val, raw_text, page_num) in extracted.items():
            cur.execute(
                """
                INSERT INTO financial_metrics
                    (company_code, company_name, fiscal_year, metric_name, metric_value, raw_text, page_num)
                VALUES (%s, %s, %s, %s, %s, %s %s)
                ON CONFLICT (company_code, fiscal_year, metric_name)
                DO UPDATE SET metric_value = EXCLUDED.metric_value,
                              raw_text = EXCLUDED.raw_text,
                              page_num = EXCLUDED.page_num;
                """,
                (company_code, company_name, year, metric_name, val, raw_text, page_num),
            )

    print(f"🏦 [{company_name} {year}] 补充资产负债/利润表科目 {len(extracted)}/{len(EXACT_TARGETS)} 项: {list(extracted.keys())}")


def run():
    pdf_files = sorted(glob.glob("data/raw/*/pdf"))
    for pdf_path in pdf_files:
        parts = Path(pdf_path).stem.split("_")
        if len(parts)  < 3:
            continue
        code, name, year = parts[0], parts[1], int(parts[2])
        extract_statement_metrics(pdf_path, code, name, year)

if __name__ == "__main__":
    run()