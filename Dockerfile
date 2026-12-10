FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PILE_DB_PATH=/app/data/pile_autoclave.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

RUN mkdir -p /app/data

EXPOSE 18488

CMD ["python3", "-m", "pile_autoclave_str.cli", "serve", "--host", "0.0.0.0", "--port", "18488"]
