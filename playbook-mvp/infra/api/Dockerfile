FROM python:3.12-slim

ARG APT_MIRROR=""
ARG UV_DEFAULT_INDEX=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_BIND_HOST=0.0.0.0 \
    API_PORT=8080

# git is required by sync-worker for deterministic snapshot commits & git diff.
# libltdl7 / libkrb5-3 / libgssapi-krb5-2 are required runtime libs for Microsoft mssql-python.
RUN if [ -n "$APT_MIRROR" ]; then \
      case "$APT_MIRROR" in http://*|https://*) MIRROR_URL="$APT_MIRROR" ;; *) MIRROR_URL="https://${APT_MIRROR}" ;; esac; \
      sed -i "s|http://deb.debian.org|${MIRROR_URL}|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
      sed -i "s|http://deb.debian.org|${MIRROR_URL}|g" /etc/apt/sources.list 2>/dev/null || true; \
    fi \
    && apt-get -o Acquire::http::Pipeline-Depth=0 -o Acquire::https::Pipeline-Depth=0 -o Acquire::Retries=3 update \
    && apt-get -o Acquire::http::Pipeline-Depth=0 -o Acquire::https::Pipeline-Depth=0 -o Acquire::Retries=3 install -y --no-install-recommends \
        git \
        ca-certificates \
        libltdl7 \
        libkrb5-3 \
        libgssapi-krb5-2 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

WORKDIR /app

RUN if [ -n "$UV_DEFAULT_INDEX" ]; then \
      pip install --no-cache-dir -i "$UV_DEFAULT_INDEX" uv; \
    else \
      pip install --no-cache-dir uv; \
    fi

COPY pyproject.toml uv.lock ./
RUN if [ -n "$UV_DEFAULT_INDEX" ]; then \
      uv export --frozen --no-dev --no-emit-project -o /tmp/requirements.txt \
      && uv venv /app/.venv \
      && uv pip install --no-config --python /app/.venv/bin/python --index-url "$UV_DEFAULT_INDEX" --require-hashes -r /tmp/requirements.txt \
      && rm -f /tmp/requirements.txt; \
    else \
      uv sync --locked --no-dev --no-install-project; \
    fi

ENV PATH="/app/.venv/bin:${PATH}"

COPY config ./config
COPY playbook_search ./playbook_search

EXPOSE 8080

CMD ["python", "-B", "-m", "playbook_search.server"]
