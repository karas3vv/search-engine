#!/usr/bin/env bash
# запускаем базу и страницу поиска одной командой
set -euo pipefail

# пути к окружению и данным считаем от папки проекта
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -x .venv/bin/python ]]; then
    python_bin="$PWD/.venv/bin/python"
else
    python_bin=python3
fi

# справка и локальный поиск не требуют запуска qdrant
previous_argument=''
for argument in "$@"; do
    if [[ "$argument" == "--help" || "$argument" == "-h" || "$argument" == "--engine=tantivy" ||
          ( "$previous_argument" == "--engine" && "$argument" == "tantivy" ) ]]; then
        exec "$python_bin" -m habr_search.web.app "$@"
    fi
    previous_argument="$argument"
done

source scripts/qdrant.sh
start_qdrant "$python_bin"

# передаём управление серверу, чтобы ctrl+c завершал приложение
exec "$python_bin" -m habr_search.web.app \
    --qdrant-url http://127.0.0.1:6333 \
    "$@"
