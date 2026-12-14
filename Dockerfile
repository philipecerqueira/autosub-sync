# Lightweight image for cloud_addon only (no PyTorch, ONNX, SciPy, or FFmpeg)
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY autosub_sync ./autosub_sync

RUN pip install --no-cache-dir ".[cloud]"

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn autosub_sync.cloud_addon.main:app --host 0.0.0.0 --port ${PORT}"]
