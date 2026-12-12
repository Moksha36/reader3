FROM python:3.12-slim-bookworm AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.11.2 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache --python /usr/local/bin/python

FROM python:3.12-slim-bookworm
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --no-create-home --uid 10001 reader \
    && install -d -o reader -g reader /app/books
WORKDIR /app
COPY --from=dependencies /app/.venv .venv
COPY server.py reader3.py pdf_processor.py ./
COPY templates/ templates/
COPY static/ static/
USER reader
EXPOSE 8123
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8123", "--workers", "1"]
