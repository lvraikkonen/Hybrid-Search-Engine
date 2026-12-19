FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_BIND_HOST=0.0.0.0 \
    API_PORT=8080

# git is required by sync-worker for deterministic snapshot commits & git diff.
# libltdl7 / libkrb5-3 / libgssapi-krb5-2 are required runtime libs for Microsoft mssql-python.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        libltdl7 \
        libkrb5-3 \
        libgssapi-krb5-2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv \
    && uv sync --locked --no-dev --no-install-project

ENV PATH="/app/.venv/bin:${PATH}"

COPY config ./config
COPY data/playbook-sampledata.sql ./data/playbook-sampledata.sql
COPY playbook_search ./playbook_search

EXPOSE 8080

CMD ["python", "-B", "-m", "playbook_search.server"]
