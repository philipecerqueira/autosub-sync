# Lightweight stateless image for cloud_addon only (no DB, PyTorch, ONNX, SciPy, or FFmpeg)
FROM python:3.12-slim

RUN groupadd -r -g 1000 appuser && useradd -r -u 1000 -g appuser -d /app appuser

WORKDIR /app
COPY --chown=appuser:appuser pyproject.toml README.md ./
COPY --chown=appuser:appuser autosub_sync ./autosub_sync

RUN pip install --no-cache-dir ".[cloud]"

USER 1000:1000

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn autosub_sync.cloud_addon.main:app --host 0.0.0.0 --port ${PORT}"]
