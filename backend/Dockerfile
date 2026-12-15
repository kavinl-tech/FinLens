FROM python:3.11-slim

# 引入官方 uv 二进制文件，极速安装锁定依赖
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# 先复制依赖声明文件以利用 Docker 构建缓存
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# 复制后端与静态前端代码
COPY backend ./backend
COPY frontend ./frontend

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]