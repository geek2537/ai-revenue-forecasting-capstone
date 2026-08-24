FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1 \
    AAVAIL_DATA_DIR=/app/cs-train \
    AAVAIL_MODEL_DIR=/app/models \
    AAVAIL_LOG_DIR=/app/logs \
    PORT=8080

EXPOSE 8080

RUN mkdir -p models logs reports/figures \
    && python -c "from model import model_train; model_train(test=False)"

CMD ["python", "app.py"]
