FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TELCO_SESSION_STORE_DIR=/var/lib/telco-ai/sessions \
    TELCO_CHECKPOINT_INTERVAL_TICKS=5

WORKDIR /app
COPY requirements-runtime.txt /app/requirements-runtime.txt
RUN pip install --no-cache-dir -r requirements-runtime.txt \
    && useradd --system --uid 10001 --home-dir /app telco \
    && install -d -o telco -g telco /var/lib/telco-ai/sessions

COPY src /app/src
COPY web /app/web
COPY docs/dataset-registry.json /app/docs/dataset-registry.json
COPY experiments /app/experiments

USER 10001:10001
VOLUME ["/var/lib/telco-ai/sessions"]
EXPOSE 8000
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/v1/ready', timeout=3).close()"
CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
