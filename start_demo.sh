#!/usr/bin/env bash
# AI Document Assistant — RPMS · Local AI: uruchomienie lokalnego serwera z interfejsem w przeglądarce.
#
#   ./start_demo.sh                 # dane w data/store tej kopii, adres http://127.0.0.1:8100/
#   PORT=8110 ./start_demo.sh       # inny port
#   DATA_DIR=data/demo ./start_demo.sh   # osobny katalog danych (np. czysta biblioteka na pokaz)
#
# Serwer nasłuchuje tylko na 127.0.0.1 i nie łączy się z internetem. Zatrzymanie: Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8100}"
DATA_DIR="${DATA_DIR:-data/store}"

# "python -m uvicorn" zamiast .venv/bin/uvicorn: skrypty w .venv/bin mają zapisaną ścieżkę z chwili instalacji
# i przestają działać po przeniesieniu katalogu projektu.
if ! .venv/bin/python -c "import uvicorn" 2>/dev/null; then
  echo "Brak środowiska .venv. Instalacja: README.md, sekcja „Uruchomienie”." >&2
  exit 1
fi
for model in models--intfloat--multilingual-e5-small models--cross-encoder--mmarco-mMiniLMv2-L12-H384-v1; do
  if [ ! -d "data/models/$model" ]; then
    echo "Brak modelu data/models/$model. Pobranie: README.md, sekcja „Uruchomienie”." >&2
    exit 1
  fi
done
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT jest zajęty — prawdopodobnie serwer już działa (otwórz http://127.0.0.1:$PORT/)." >&2
  echo "Zatrzymaj go klawiszami Ctrl+C w jego oknie terminala albo uruchom z innym portem: PORT=8110 ./start_demo.sh" >&2
  exit 1
fi

mkdir -p "$DATA_DIR"
echo "AI Document Assistant: http://127.0.0.1:$PORT/   (dane: $DATA_DIR, zatrzymanie: Ctrl+C)"
export DATA_DIR HF_HUB_OFFLINE=1
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
