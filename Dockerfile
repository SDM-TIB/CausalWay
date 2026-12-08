# CausalWay — Studio (web app) + library in one image.
#
#   docker compose up -d --build          # then open http://localhost:8123
#
# Two stages: Node builds the React front end into web/dist, then a slim Python 3.11
# image installs the scientific stack (CPU-only torch) and serves API + front end from
# ONE uvicorn process on port 8123. One process is not a tuning choice: projects live in
# that process's memory (service/api/main.py, PROJECTS), so a second worker would not see
# the first one's projects. Restarting the container deletes every project; Studio's
# Export menu is the only way to keep one.
#
# No secrets are baked in. GES-Prior's LLM keys come from the environment at run time
# (see docker-compose.yml); without a key every other method, all fitting and all
# inference still work, and GES-Prior runs from imported priors.

# --------------------------------------------------------------- front end ---
# Built on the build machine's own platform: its output (HTML/JS/CSS) is the same for
# every target, so a multi-arch build does not run npm under emulation.
FROM --platform=$BUILDPLATFORM node:22-bookworm-slim AS web
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ------------------------------------------------------------------ runtime ---
FROM python:3.11-slim-bookworm

ARG VERSION=dev
LABEL org.opencontainers.image.title="CausalWay Studio" \
      org.opencontainers.image.description="Causal discovery, causal modelling and counterfactual reasoning over knowledge-graph properties (web app + library)" \
      org.opencontainers.image.source="https://github.com/SDM-TIB/CausalWay" \
      org.opencontainers.image.url="https://github.com/SDM-TIB/CausalWay" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.vendor="Scientific Data Management Group, TIB" \
      org.opencontainers.image.version="${VERSION}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# unixodbc: SDM-RDFizer imports pyodbc, whose wheel links libodbc at import time.
# libgomp1: OpenMP runtime for torch / scikit-learn. tini: reaps the RDFizer subprocesses.
RUN apt-get update \
 && apt-get install -y --no-install-recommends unixodbc libgomp1 tini \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch first, from the CPU wheel index: the default PyPI wheel drags in ~3 GB of CUDA.
COPY requirements.txt docker/constraints.txt /tmp/deps/
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch==$(sed -n 's/^torch==//p' /tmp/deps/constraints.txt)" \
 && grep -v -E '^(jupyter|pytest)\b' /tmp/deps/requirements.txt > /tmp/deps/serve.txt \
 && pip install -r /tmp/deps/serve.txt -c /tmp/deps/constraints.txt \
 && rm -rf /tmp/deps

COPY LICENSE NOTICE README.md requirements.txt ./
COPY algs/ algs/
COPY causalway/ causalway/
COPY runners/ runners/
COPY service/ service/
COPY examples/ examples/
COPY kgs/ttls/ kgs/ttls/
# The two flat-table samples Studio lists (service/api/main.py, SAMPLES).
COPY kgs/csvs/metabolic_clinic.csv kgs/csvs/child.csv kgs/csvs/
COPY --from=web /src/web/dist web/dist

# The code files stay root-owned, so the service user cannot modify them. It writes to
# /tmp (uploads, RML runs, export bundles) and may create new files in /app itself,
# which is where examples/quickstart.py writes quickstart_causal_layer.ttl.
# chmod: COPY keeps the build machine's file modes, and an owner-only file in a checkout
# (git does not record read bits) would be unreadable for the service user.
RUN useradd --create-home --uid 10001 causalway \
 && chmod -R a+rX /app \
 && chown causalway:causalway /app
USER causalway
ENV PYTHONPATH=/app

EXPOSE 8123
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8123/api/samples', timeout=4)"

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "uvicorn", "service.api.main:app", "--app-dir", "/app", \
     "--host", "0.0.0.0", "--port", "8123", "--timeout-keep-alive", "75", "--workers", "1"]
