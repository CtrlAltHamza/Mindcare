# # FROM python:3.10-slim

# # WORKDIR /app

# # # System deps
# # RUN apt-get update && apt-get install -y --no-install-recommends \
# #     gcc g++ && rm -rf /var/lib/apt/lists/*

# # # Python deps
# # COPY requirements.txt .
# # RUN pip install --no-cache-dir -r requirements.txt

# # # Copy API files
# # COPY api/ ./api/
# # COPY models/ ./models/

# # WORKDIR /app/api

# # ENV MODELS_DIR=/app/models
# # ENV PORT=5000

# # EXPOSE 5000

# # CMD ["python", "app.py"]


# FROM python:3.11-slim

# RUN apt-get update && apt-get install -y --no-install-recommends \
#     ffmpeg libsndfile1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# WORKDIR /app
# COPY backend/requirements.txt ./requirements.txt
# RUN pip install --no-cache-dir --timeout 300 --retries 10 -r requirements.txt

# COPY backend/ ./backend/
# COPY model_files/ ./model_files/

# ENV MINDCARE_MODEL_ROOT=/app/model_files
# ENV MINDCARE_CARE_DB=/tmp/mindcare_care.sqlite3
# ENV MINDCARE_PORTAL_DB=/tmp/accounts.db
# ENV MINDCARE_UPLOAD_DIR=/tmp/uploads
# ENV MINDCARE_HF_CACHE=/tmp/huggingface/hub
# ENV MINDCARE_WHISPER_SIZE=small
# ENV MINDCARE_URDU_MODEL_SOURCE=hf
# ENV MINDCARE_URDU_ALLOW_HF_DOWNLOAD=1
# ENV MINDCARE_URDU_HF_REVISION=2c9fd36d16f5ffc19ecce35e59d353b09782a886
# ENV HF_HOME=/tmp/huggingface
# ENV HF_HUB_DISABLE_PROGRESS_BARS=1
# ENV TF_ENABLE_ONEDNN_OPTS=0
# ENV OMP_NUM_THREADS=2
# ENV MKL_NUM_THREADS=2
# ENV CUDA_VISIBLE_DEVICES=""
# ENV PYTHONPATH=/app/backend
# ENV PORT=7860

# EXPOSE 7860
# CMD ["gunicorn", "--workers", "1", "--threads", "2", "--bind", "0.0.0.0:7860", "--timeout", "300", "backend.app:app"]

FROM python:3.12-slim

# System deps for audio (ffmpeg/libsndfile) + OpenCV/vision (libgl1/libglib2.0-0)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

FROM python:3.12-slim

WORKDIR /app/backend

# Install dependencies if requirements.txt is inside backend/ (or use /app/requirements.txt if at root)
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ .

EXPOSE 5000

# Adjust 'app:app' if your Flask instance or entry file is named differently
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
