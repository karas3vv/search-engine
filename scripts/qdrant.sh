# запускаем общий контейнер и ждём, пока qdrant начнёт принимать запросы
start_qdrant() {
    local python_bin="$1"
    docker compose up -d qdrant
    "$python_bin" - <<'PY'
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

client = build_opener(ProxyHandler({}))
for attempt in range(30):
    try:
        with client.open('http://127.0.0.1:6333/collections', timeout=1):
            break
    except (URLError, OSError):
        time.sleep(1)
else:
    raise SystemExit('qdrant не ответил; проверьте контейнер: docker compose logs qdrant')
PY
}
