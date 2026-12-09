FROM python:3.11-slim

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_XET=1 \
    MINDCARE_LITE_MODE=1 \
    OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY backend_railway /app/backend_railway
RUN pip install --no-cache-dir --timeout 120 -r /app/backend_railway/requirements.txt

EXPOSE 5000
CMD ["sh", "-c", "gunicorn --workers 1 --threads 2 --timeout 30 --bind 0.0.0.0:${PORT:-5000} backend_railway.app:app"]
