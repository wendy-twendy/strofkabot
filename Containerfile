FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN grep -q '==' requirements.txt || { echo "Generate runtime pins with deploy/lock_requirements.sh" >&2; exit 1; }
RUN pip install --no-cache-dir -r requirements.txt

COPY strofkabot/ ./strofkabot/
VOLUME /app/data

CMD ["python", "strofkabot/llumi.py"]
