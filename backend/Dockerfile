# Lightweight Python base image
FROM python:3.12-slim

# Prevent Python from buffering logs or writing .pyc cache files
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install backend Python packages first (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy FastAPI application code
COPY app ./app

# Make sure the data folder exists for PDFs and FAISS/BM25 indexes
RUN mkdir -p /app/data

EXPOSE 8000

# Run FastAPI inside the container
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]