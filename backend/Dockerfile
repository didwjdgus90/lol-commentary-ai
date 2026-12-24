FROM ghcr.io/astral-sh/uv:0.12.5 AS uv
FROM python:3.13-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# Keep cached dependencies when only application code changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

USER 10001:10001
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "lol_commentary_backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
