FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/backend:/app \
    MINDCARE_MODEL_DIR=/app/models \
    MINDCARE_RETENTION=off \
    MINDCARE_PERSIST_WEBCAM_FRAMES=0

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2' \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt \
       'gunicorn>=23,<24' google-genai pypdf python-docx requests \
    && python -m pip check

RUN useradd --create-home --uid 1000 mindcare && chown mindcare:mindcare /app
COPY --chown=mindcare:mindcare backend/ ./backend/
COPY --chown=mindcare:mindcare models/ ./models/
COPY --chown=mindcare:mindcare vector_store/ ./vector_store/
COPY recommendations.py ./

USER mindcare
EXPOSE 7860
CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 4 --timeout 600 --bind 0.0.0.0:${PORT:-7860} app:app"]
