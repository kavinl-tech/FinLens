# backend/app/main.py

import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import AsyncOpenAI

load_dotenv()

app = FastAPI(title="FinAudit-Agent API", version = "0.1.0")

# 允许前端跨域调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

llm_client = AsyncOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)

class ChatRequest(BaseModel):
    query: str

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "FinAudit-Agent"}

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE 流式输出接口 Demo"""
    async def event_generator():
        stream = await llm_client.chat.completions.create(
            model = os.getenv("LLM_MODEL", "deepseek-chat"),
            messages = [
                {"role": "system","content": "你是一位专业的A股上市公司财务审计助手。"},
                {"role": "user", "content": req.query},
            ],
            stream = True,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {delta}\n\n"
        yield f"data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")