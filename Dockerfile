# The app image: FastAPI backend + the static chat UI. Caddy (HTTPS) and Qdrant are separate containers in docker-compose.yml;
# on Railway the platform terminates HTTPS and this image runs alone (docs/deploy-railway.md). Everything that must survive a restart lives in /data (a mounted volume).

FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
# --frozen: exactly what uv.lock says (CPU-only torch on Linux, see pyproject.toml); no project install, it is not a package
# UV_SYNC_ARGS: extra uv sync flags, e.g. "--extra tracing" (docker-compose.yml passes the UV_SYNC_ARGS variable through)
ARG UV_SYNC_ARGS="--extra rust"  # Railway/Voyage default: no torch. Python Docling or the local reranker need "--extra local"
RUN uv sync --frozen --no-dev --no-install-project $UV_SYNC_ARGS


FROM python:3.13-slim
# libgl1 + libglib2.0-0: OpenCV (used by Docling's layout and OCR models) needs them; curl: the health check
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home app && mkdir /data && chown app:app /data
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
COPY agent ./agent
COPY backend ./backend
COPY docker-entrypoint.sh ./
RUN sed -i 's/$//' docker-entrypoint.sh  # LF only, whatever the checkout did

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    HF_HOME=/data/hf \
    XDG_CACHE_HOME=/data/cache \
    ANONYMIZED_TELEMETRY=False
# HF_HOME: the reranker and Docling models are downloaded on first use; keeping them in /data means once, not per container
# no USER line: docker-entrypoint.sh drops to uid 1000 after fixing the owner of /data
EXPOSE 8000
# $PORT: Railway tells the app which port to listen on; 8000 everywhere else
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 CMD sh -c 'curl -fs http://localhost:${PORT:-8000}/health' || exit 1
# Behind Caddy the real client address is in X-Forwarded-For, and the login lockout and sign-up throttle are per address.
# uvicorn believes that header only from the addresses in FORWARDED_ALLOW_IPS (its own default is 127.0.0.1, kept here), so a client
# that reaches the port directly cannot invent addresses. docker-compose.yml sets it to Caddy's address; set it to your proxy's if you run the image another way.
ENV FORWARDED_ALLOW_IPS=127.0.0.1
ENTRYPOINT ["sh", "/app/docker-entrypoint.sh"]
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
