#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'Required command not found: %s\n' "$1" >&2
    exit 1
  fi
}

require_command python3
require_command node
require_command npm
require_command curl

python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python 3.10 or newer is required; found {sys.version.split()[0]}.")
print(f"Using Python {sys.version.split()[0]}.")
PY
printf 'Using Node.js %s, npm %s.\n' "$(node --version)" "$(npm --version)"

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

(
  cd Mindcare_Frontend
  npm install
)

copy_env_if_missing() {
  local example="$1"
  local destination="$2"
  if [[ -f "$example" && ! -f "$destination" ]]; then
    cp "$example" "$destination"
    printf 'Created %s from its example.\n' "$destination"
  fi
}
copy_env_if_missing backend/.env.example backend/.env
copy_env_if_missing Mindcare_Frontend/.env.example Mindcare_Frontend/.env
printf 'Review backend/.env and Mindcare_Frontend/.env. GEMINI_API_KEY is optional; set it only to enable the hosted companion integration.\n'

if git lfs version >/dev/null 2>&1; then
  git lfs pull
fi

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
.venv/bin/python - <<'PY'
from backend.model_paths import ModelPaths

paths = ModelPaths()
required = {
    "vision ConvNeXt ONNX": (paths.vision_convnext, 1_000_000),
    "text disorder ONNX": (paths.text_disorder_onnx, 1_000_000),
    "audio fusion ONNX": (paths.audio_fusion, 1_000),
    "fusion gate ONNX": (paths.fusion_gate, 1_000),
}
missing = [
    f"{label}: {path}"
    for label, (path, minimum_size) in required.items()
    if not path.is_file() or path.stat().st_size < minimum_size
]
if missing:
    raise SystemExit("Required model artifacts are missing or still LFS pointers:\n" + "\n".join(missing))
print(f"Verified {len(required)} model artifacts under {paths.root}.")
PY
(
  cd backend
  "$ROOT_DIR/.venv/bin/python" -c "import app; print('Flask backend import smoke check passed.')"
)

mkdir -p logs
STAMP="$(date +%Y%m%d-%H%M%S)"
if ! (curl --silent --fail http://127.0.0.1:5000/api/health >/dev/null 2>&1); then
  .venv/bin/python backend/app.py >"logs/backend-$STAMP.log" 2>"logs/backend-$STAMP.err.log" &
fi
if ! (curl --silent --fail http://127.0.0.1:3000/ >/dev/null 2>&1); then
  (
    cd Mindcare_Frontend
    npm run dev -- --host 127.0.0.1
  ) >"logs/frontend-$STAMP.log" 2>"logs/frontend-$STAMP.err.log" &
fi

backend_ready=false
frontend_ready=false
for _ in $(seq 1 45); do
  if curl --silent --fail http://127.0.0.1:5000/api/health >/dev/null 2>&1; then
    backend_ready=true
  fi
  if curl --silent --fail http://127.0.0.1:3000/ >/dev/null 2>&1; then
    frontend_ready=true
  fi
  if [[ "$backend_ready" == true && "$frontend_ready" == true ]]; then
    break
  fi
  sleep 1
done
if [[ "$backend_ready" != true || "$frontend_ready" != true ]]; then
  printf 'Startup timed out. Check logs in %s/logs.\n' "$ROOT_DIR" >&2
  exit 1
fi

printf '\nMindCare is running:\n'
printf '  Patient Portal:    http://localhost:3000/\n'
printf '  Counsellor Portal: http://localhost:3000/counsellor/portal\n'
printf '  Flask API:         http://localhost:5000/api/health\n'
printf 'Logs: %s/logs\n' "$ROOT_DIR"
