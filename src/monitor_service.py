"""HTTP-сервис мониторинга дрейфа на стандартной библиотеке Python.

Запуск:
  python src/monitor_service.py --port 8765

Эндпоинты:
  GET  /health           — проверка доступности;
  GET  /drift/summary    — сводка PSI по реальным отчётным когортам;
  POST /drift/check      — оценка нового потока признаков.

Пример запроса:
  {"features": {"tx_count": [10, 12, 15, 9, 11, 13, 8, 14]}}
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from drift_monitor import evaluate, load_reference


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "docs" / "drift_reference.json"
PSI_SUMMARY_PATH = ROOT / "docs" / "cohort_psi.csv"


def make_handler(reference: dict, psi_summary: pd.DataFrame | None):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, {
                    "status": "ok",
                    "features": list(reference["columns"]),
                })
                return
            if self.path == "/drift/summary":
                if psi_summary is None:
                    self._send(404, {"error": "Файл cohort_psi.csv не найден"})
                    return
                self._send(200, json.loads(psi_summary.to_json(orient="records")))
                return
            self._send(404, {"error": "Неизвестный маршрут"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/drift/check":
                self._send(404, {"error": "Неизвестный маршрут"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                features = payload["features"]
                current = pd.DataFrame(features)
                if current.empty:
                    raise ValueError("features не содержит наблюдений")
                result = evaluate(reference, current)
                self._send(200, result)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                self._send(400, {"error": str(error)})

        def log_message(self, format: str, *args) -> None:
            sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reference", default=str(REFERENCE_PATH))
    args = parser.parse_args()

    reference = load_reference(args.reference)
    psi_summary = None
    if PSI_SUMMARY_PATH.exists():
        psi_summary = pd.read_csv(PSI_SUMMARY_PATH)

    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(reference, psi_summary)
    )
    print(f"Сервис мониторинга: http://{args.host}:{args.port}")
    print("Остановка: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
