FROM python:3.13-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Packages change less often than the code, so they get their own layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
# The model goes into the image, so the container needs no internet when it runs.
RUN CITEWELL_MODEL_DIR=/models /app/.venv/bin/citewell download-model && chmod -R a+rX /models

FROM python:3.13-slim-trixie
RUN useradd --uid 10001 --create-home citewell
WORKDIR /app
COPY --from=build /models /models
COPY --from=build /app/.venv /app/.venv
COPY data ./data
ENV PATH=/app/.venv/bin:$PATH CITEWELL_MODEL_DIR=/models HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
USER citewell
EXPOSE 8095
ENTRYPOINT ["citewell"]
CMD ["serve", "--host", "0.0.0.0"]
