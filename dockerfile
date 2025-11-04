FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN uv sync --locked

COPY . .

EXPOSE 8080

CMD ["uv", "run", "uvicorn", "predict:app", "--host=0.0.0.0", "--port=8080"]