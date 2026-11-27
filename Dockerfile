# The Streamlit app in a container: docker build -t mot-failure . && docker run -p 8501:8501 mot-failure
FROM python:3.12-slim

# uv, pinned to the version CI uses
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# 1. dependencies only (cached unless the lock file changes)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 2. the project and the files the app reads (see .dockerignore for what is left out)
COPY src ./src
COPY app ./app
COPY data/app ./data/app
COPY data/lookup ./data/lookup
COPY data/processed ./data/processed
COPY models/final_model.joblib models/metrics.json ./models/
RUN uv sync --locked --no-dev

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["uv", "run", "--no-sync", "streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
