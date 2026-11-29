FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_MODEL_REPO="idkwhattokeep/toxic-comment-roberta-int8"

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Bake the 120 MB INT8 model into the container image during build
RUN python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id=os.environ['HF_MODEL_REPO'], repo_type='model', local_dir='/app/artifacts/production')"

COPY src/__init__.py src/config.py src/preprocessing.py ./src/
COPY api/ ./api/
COPY bot/ ./bot/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]