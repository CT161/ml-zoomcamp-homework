	FROM python:3.12.1-slim-bookworm

	COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
	WORKDIR /code

	ENV PATH="/code/.venv/bin:$PATH"

	COPY "pyproject.toml" "uv.lock" ".python-version" ./
RUN uv sync --locked --no-install-project
	COPY "app.py" "clothing-model.onnx" ./

	EXPOSE 8080

	ENTRYPOINT ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
