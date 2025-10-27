FROM python:3.11-slim AS runtime

# System deps for Pillow 
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libjpeg62-turbo libpng16-16 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

# Create non-root user
RUN useradd -m -u 10001 appuser
WORKDIR /app

# Copy and install requirements first for better layer caching
ADD ./ /app/
RUN pip install --no-cache-dir -r requirements.txt

# Ensure model dir exists even if volume is used
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz')" || exit 1

CMD ["uvicorn", "mlflow_inference:app", "--host", "0.0.0.0", "--port", "8080"]