#!/usr/bin/env bash
# Cài đặt lần đầu (Linux/macOS/Git Bash). Chạy từ thư mục gốc dự án.
set -euo pipefail
cd "$(dirname "$0")"

echo "== Backend =="
cd backend
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate
pip install -U pip
pip install -r requirements.txt

if [ "${1:-}" = "--ml" ]; then
  echo "== Model thật (cần GPU NVIDIA) =="
  echo "Cài PyTorch bản CUDA trước nếu chưa có: https://pytorch.org/get-started/locally/"
  pip install -r requirements-ml.txt
  mkdir -p vendor
  if [ ! -d vendor/TrackNetV3 ]; then
    git clone --depth 1 https://github.com/qaz812345/TrackNetV3.git vendor/TrackNetV3
  fi
  mkdir -p vendor/TrackNetV3/ckpts
  echo
  echo "!! Còn 1 bước thủ công: tải checkpoint TrackNetV3 (Google Drive):"
  echo "   https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view"
  echo "   giải nén, đặt TrackNet_best.pt và InpaintNet_best.pt vào backend/vendor/TrackNetV3/ckpts/"
fi
deactivate

echo "== Frontend =="
cd ../frontend
npm install
[ -f .env.local ] || cp .env.local.example .env.local
echo "Xong. Chạy: ./dev.sh   (thêm BW_MOCK=1 để thử không cần GPU)"
