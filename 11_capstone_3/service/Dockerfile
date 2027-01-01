# syntax=docker/dockerfile:1

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    CHECKPOINT_PATH=/app/development/checkpoints/tomato__MobileNet_V3_Small__epoch_08__2026-12-24_12-11-15.pth

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY service/pyproject.toml service/uv.lock service/.python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY service/predict.py /app/service/predict.py
COPY development/checkpoints/tomato__MobileNet_V3_Small__epoch_08__2026-12-24_12-11-15.pth /app/development/checkpoints/tomato__MobileNet_V3_Small__epoch_08__2026-12-24_12-11-15.pth

EXPOSE 8080

CMD ["uv", "run", "--no-sync", "uvicorn", "service.predict:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
