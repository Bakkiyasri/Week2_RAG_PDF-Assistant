# Lightweight Python base image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install Streamlit + requests
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Streamlit UI code
COPY app.py .

EXPOSE 8501

# Run Streamlit so it accepts connections from outside the container
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]