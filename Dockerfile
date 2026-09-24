# Companion code for "ALL in One LLM Knowledge"
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: check the setup. Override the command to run any chapter, e.g.
#   docker compose run --rm book python ch07_structured/claims_agent.py
CMD ["python", "smoke_test.py"]
