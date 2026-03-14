FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY app.py .
COPY model_def.py .
COPY model_weights.pth .

ENV PORT=8080
ENV MODEL_PATH=/app/model_weights.pth
ENV PYTHONUNBUFFERED=1

EXPOSE 8080

CMD ["python3", "-m", "uvicorn", "app:app", \
     "--host", "0.0.0.0", \
     "--port", "8080", \
     "--workers", "2"]