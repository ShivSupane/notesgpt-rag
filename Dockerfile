FROM python:3.11-slim

# Set up a non-root user (Hugging Face Spaces runs as UID 1000)
RUN useradd -m -u 1000 user

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    CHROMA_PERSIST_DIR=/app/data/chroma_db \
    UPLOAD_DIR=/app/data/uploads \
    PORT=7860

WORKDIR /app

# Install system dependencies required by native wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install production Python dependencies first for better layer caching
COPY --chown=user requirements-prod.txt ./requirements-prod.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-prod.txt

# Copy backend source code and ensure writable data directories
COPY --chown=user app ./app
RUN mkdir -p /app/data/chroma_db /app/data/uploads && chown -R user:user /app/data

USER user

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
