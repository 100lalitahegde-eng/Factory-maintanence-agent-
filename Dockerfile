FROM python:3.12-slim
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 OLLAMA_HOST=http://ollama:11434 OLLAMA_BASE_URL=http://ollama:11434
COPY requirements-ml.txt .
COPY maintenance-rag/requirements*.txt maintenance-rag/
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-ml.txt -r maintenance-rag/requirements-chain.txt 'fastapi>=0.115,<1' 'uvicorn>=0.30,<1' ruff httpx
COPY src src
COPY data data
RUN python -m factory_maintenance.train --metrics /tmp/metrics.json
COPY maintenance-rag maintenance-rag
WORKDIR /app/maintenance-rag
CMD ["uvicorn","service:app","--host","0.0.0.0","--port","8000","--workers","1"]
