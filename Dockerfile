FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MEMORY_DATA_DIR=/app/.memory_data \
    MEMORY_INDEXING_ENABLED=true \
    MEMORY_INDEX_BACKEND=embedded

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts

RUN pip install --no-cache-dir -e . httpx

EXPOSE 8000

CMD ["uvicorn", "memory_engine.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
