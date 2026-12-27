# MergeSE - container image. For computers without a graphics card: the PyTorch in it only uses the CPU.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/data/hf \
    MERGESE_HOST=0.0.0.0

# curl is for the health check below, tini passes signals on and clears away ended processes.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates tini && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Exact versions, checked against their hashes. CONTRIBUTING.md says when and how to refresh them.
COPY requirements.lock /app/requirements.lock
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock

COPY . /app

# The server runs as root inside the container, because the volumes of existing installations belong to root.
RUN mkdir -p /data/hf /app/artifacts /app/uploads
VOLUME ["/data/hf", "/app/artifacts", "/app/uploads"]

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 CMD curl -fsS http://localhost:8765/api/health || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]
# One worker process, many threads: server/gunicorn_conf.py says why. Change it there, not here.
CMD ["gunicorn", "-c", "python:server.gunicorn_conf", "server.app:app"]
