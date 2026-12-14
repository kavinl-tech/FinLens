# scripts/ingest_report.py
import os 
import re
import uuid
import glob
from pathlib import Path
from dotenv import load_dotenv
import psycopg2
import pdfplumber
import fitz
from openai import OpenAI
from qdrant_client import QdrantClient, models

load_dotenv()

# 初始化客户端
pg_conn = psycopg2.connect(os.getenv("POSTGRES_DSN"))
pg_conn.autocommit = True

qdrant = QdrantClient(url = os.getenv("QDRANT_URL"))
COLLECTION_NAME = "fin_reports"
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", 1024))

embed_client = OpenAI(
    api_key = os.getenv("EMBEDDING_API_KEY"),
    base_url = os.getenv("EMBEDDING_BASE_URL"),
)

def init_storage():
    """1.初始化 PostgreSQL 表结构 & Qdrant 集合"""
    with pg_conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS financial_metrics (
                id SERIAL PRIMARY KEY,
                company_code VARCHAR(16) NOT NULL,
                company_name VARCHAR(64) NOT NULL,
                fiscal_year INT NOT NULL,
                metric_name VARCHAR(128) NOT NULL,
                metric_value DOUBLE PRECISION,
                raw_text TEXT,
                page_num INT,
                UNIQUE(company_code, fiscal_year, metric_name)
            );
        """)

    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name = COLLECTION_NAME,
            vectors_config= models.VectorParams(
                size = EMBEDDING_DIM, distance = models.Distance.COSINE
            ),
        )
    print("✅️ 存储层初始化完成 (PostgreSQL + Qdrant)")

def parse_number(text: str):
    """清洗财务表格数字（去逗号、空格、处理负数）"""
    if not text:
        return None
    cleaned = re.sub(r"[,\s￥¥元]", "", str(text))
    match = re.search(r"-?\d+(\.\d+)?", cleaned)
    return float(match.group()) if match else None


def extract_core_metrics(pdf_path: str, company_code: str, company_name: str, year: int):
    """2. 结构化轨道：从前20页提取《主要会计数据和财务指标》写入 PostgreSQL"""
    target_keywords = [
        "营业收入",
        "归属于上市公司的净利润",
        "归属于上市公司股东的扣除非经常性损益的净利润",
        "经营活动产生的现金流量净额",
        "归属于上市公司股东的净资产",
        "总资产",
    ]

    extracted = {}

    with pdfplumber.open(pdf_path) as pdf:
        # 主要会计数据表通常出现在前20页
        for page_idx, page in enumerate(pdf.pages[:20], start = 1):
            text = page.extract_text() or ""
            if "主要会计数据" not in text and "营业收入" not in text:
                continue
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    if not row or len(row) < 2 or not row[0]:
                        continue
                    row_lable = re.sub(r"\s+", "", str(row[0]))
                    for kw in target_keywords:
                        if kw in row_lable and kw not in extracted:
                            #  通常第2列是本报告期数据
                            val = parse_number(row[1]) # type: ignore
                            if val is not None:
                                extracted[kw] = (val, str(row[1]), page_idx)

    with pg_conn.cursor() as cur:
        for metric_name, (val, raw_text, page_num) in extracted.items():
            cur.execute("""
                INSERT INTO financial_metrics 
                    (company_code, company_name, fiscal_year, metric_name, metric_value, raw_text, page_num)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (company_code, fiscal_year, metric_name)
                DO UPDATE SET metric_value = EXCLUDED.metric_value, page_num = EXCLUDED.page_num;
            """, (company_code, company_name, year, metric_name, val, raw_text, page_num))

        print(f"✅️ [{company_name} {year}] 结构化指标入库 {len(extracted)} 项： {list(extracted.keys())}")

def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100):
    """简单滑动窗口切块(V2.0 将升级为按章节标题父块切块)"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) >50:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def get_embeddings(texts: list[str]) -> list[list[float]]:
    resp = embed_client.embeddings.create(
        model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        input = texts,
    )
    return [item.embedding for item in resp.data]

def ingest_text_to_qdrant(pdf_path: str, company_code: str, company_name: str, year: int, max_pages: int  = 60):
    """3. 非结构化轨道：提取前 N 页（涵盖公司简介 + 管理层讨论与分析）切块入库 Qdrant"""
    doc = fitz.open(pdf_path)
    all_chunks = []

    # 先取前 60 页（已覆盖 A 股年报最核心的“管理层讨论与分析”章节），调试快且省 Token
    for page_idx in range(min(len(doc), max_pages)):
        text = doc[page_idx].get_text("text")
        for idx, c in enumerate(chunk_text(text)): # type: ignore
            all_chunks.append({
                "text": c,
                "page_num": page_idx + 1,
                "chunk_idx": idx,
            })

    # 分批向量化并写入Qdrant (每批 20 条防止超限)
    batch_size = 20
    total_inserted = 0
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i: i + batch_size]
        vectors = get_embeddings([item["text"] for item in batch])
        points = [
            models.PointStruct(
                id = str(uuid.uuid4()),
                vector = vec,
                payload = {
                    "company_code": company_code,
                    "company_name": company_name,
                    "fiscal_year": year,
                    "page_num": item["page_num"],
                    "text": item["text"],
                }
            )
            for item, vec in zip(batch, vectors) 
        ]
        qdrant.upsert(collection_name=COLLECTION_NAME, points = points)
        total_inserted += len(points)

    print(f"📚 [{company_name} {year}] 文本切片入库 Qdrant 共 {total_inserted} 条")

def run_all():
    init_storage()
    pdf_files = sorted(glob.glob("data/raw/*.pdf"))
    if not pdf_files:
        print("⚠️ 未在data/raw 下找到PDF文件，请检查路径与命名(如600519_贵州茅台_2025.pdf)")
        return
    for pdf_path in pdf_files:
        stem = Path(pdf_path).stem
        parts = stem.split("_")
        if len(parts) < 3:
            print(f"⚠️ 跳过命名不规范的文件： {pdf_path}")
            continue
        code, name, year = parts[0], parts[1], int(parts[2])
        print(f"\n🚀 开始处理： {name} ({code}) - {year}年报")
        extract_core_metrics(pdf_path, code, name, year)
        ingest_text_to_qdrant(pdf_path, code, name, year)

if __name__ == "__main__":
    run_all()
