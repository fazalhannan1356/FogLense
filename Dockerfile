# CPU-only deployment candidate. Build on linux/amd64.
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY . /app
RUN bash ./setup.sh \
    && useradd --create-home --uid 10001 foglens \
    && chown -R foglens:foglens /app
USER foglens
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=8s --start-period=120s --retries=3 \
 CMD ["/app/.venv/bin/python", "-c", "import os,urllib.request; token=os.getenv('FOGLENS_API_TOKEN',''); req=urllib.request.Request('http://127.0.0.1:8000/api/v1/health',headers={'Authorization':'Bearer '+token} if token else {}); urllib.request.urlopen(req,timeout=5).close()"]
CMD ["/app/.venv/bin/python","-m","uvicorn","foglens.web:app","--host","0.0.0.0","--port","8000","--workers","1"]
