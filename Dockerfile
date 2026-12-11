FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY req.txt .
RUN pip install --no-cache-dir -r req.txt

COPY . .

EXPOSE 8001

# one worker: the message batcher and per-customer lock live in this process's memory
CMD ["sh", "-c", "python -m scripts.create_db && uvicorn main:app --host 0.0.0.0 --port 8001 --workers 1"]
