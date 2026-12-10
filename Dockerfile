# Serving image: the API, its locked dependencies and one exported model. No training code runs here.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
RUN useradd --uid 1000 --create-home app
WORKDIR /app
COPY --from=build /app/.venv ./.venv
# `make export` writes the champion here, so the image needs no registry and one tag is one model.
COPY dist/model ./model
ENV PATH="/app/.venv/bin:$PATH" MODEL_URI=/app/model PYTHONUNBUFFERED=1
USER 1000
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=2)"]
CMD ["uvicorn", "credit_risk.serve:app", "--host", "0.0.0.0", "--port", "8000"]
