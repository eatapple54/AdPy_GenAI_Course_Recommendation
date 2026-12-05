FROM python:3.10-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0
WORKDIR /app

COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --extra web --no-dev --no-install-project --no-cache
COPY scripts/ ./scripts/
RUN uv sync --locked --extra web --no-dev --no-cache \
    && useradd --create-home --uid 10001 gradio
COPY data/ ./data/

USER gradio
EXPOSE 7860
CMD ["/app/.venv/bin/python", "scripts/gradio_app.py"]
