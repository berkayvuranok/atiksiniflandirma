#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Sanal ortam oluşturuluyor..."
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi

echo "Atık Sınıflandırma Arayüzü başlatılıyor: http://127.0.0.1:8000"
.venv/bin/python app.py
