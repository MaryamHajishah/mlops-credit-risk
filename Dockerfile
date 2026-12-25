# Serving image: the API, its locked dependencies and one exported model. No training code runs here.
# Base images are pinned by digest. The runtime stage then applies Debian package updates (security fixes
# included), so a rebuild can differ: the SBOM and the signed provenance record what shipped.
# Dependabot proposes new digests.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# Apply Debian package updates (security fixes included) at build: docs/decisions/0001-apply-debian-updates-at-image-build.md
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
RUN useradd --uid 1000 --create-home app
WORKDIR /app
COPY --from=build /app/.venv ./.venv
# `make export` writes the champion here, so the image needs no registry and one tag is one model.
ARG MODEL=dist/model
COPY ${MODEL} ./model
ENV PATH="/app/.venv/bin:$PATH" MODEL_URI=/app/model PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true
USER 1000
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=2)"]
CMD ["uvicorn", "credit_risk.serve:app", "--host", "0.0.0.0", "--port", "8000"]
