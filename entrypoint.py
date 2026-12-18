"""Container start. Gunicorn must be reachable from the platform proxy.

A bind of 127.0.0.1 accepts connections only from inside the container.
The host proxy connects to the container's network interface, gets
connection refused, and answers 502. This process replaces itself with
Gunicorn on 0.0.0.0:$PORT so that address cannot be dropped by a shell
command or a config-file override.
"""

import os
import subprocess
import sys
import time
import urllib.request

port = os.environ.get("PORT", "5000").strip() or "5000"
ocr_port = "5001"
workers = os.environ.get("WEB_CONCURRENCY", "1").strip() or "1"
# Threads let /health and other requests answer while a long OCR runs; the OCR
# engine pool inside the process is shared and thread-safe.
threads = os.environ.get("GUNICORN_THREADS", "4").strip() or "4"
timeout = os.environ.get("GUNICORN_TIMEOUT", "600").strip() or "600"
gunicorn_path = os.path.join(
    os.path.dirname(sys.executable),
    "gunicorn",
)

# A host GUNICORN_CMD_ARGS like --bind=127.0.0.1:5000 would otherwise
# override the config file and cause the 502 you saw in deploy logs.
os.environ.pop("GUNICORN_CMD_ARGS", None)

# Paddle runs in this process only. The public server never imports it, so a
# native PDF can be read while a scan is still in OCR.
ocr_env = os.environ.copy()
ocr_env["OCR_SERVICE"] = "1"
ocr_env.pop("OCR_UPSTREAM", None)
# Match request slots to independent engines. The public server has its own threads.
ocr_threads = str(max(1, int(ocr_env.get("PADDLEOCR_WORKERS") or "2")))
ocr_env["PADDLEOCR_WORKERS"] = ocr_threads
ocr_env["WEB_CONCURRENCY"] = "1"
ocr_proc = subprocess.Popen(
    [
        gunicorn_path,
        "--bind",
        f"127.0.0.1:{ocr_port}",
        "--workers",
        "1",
        "--worker-class",
        "gthread",
        "--threads",
        ocr_threads,
        "--timeout",
        timeout,
        "--graceful-timeout",
        "30",
        "--access-logfile",
        "-",
        "--error-logfile",
        "-",
        "app:app",
    ],
    env=ocr_env,
)
health = f"http://127.0.0.1:{ocr_port}/health"
deadline = time.time() + 180
while time.time() < deadline:
    if ocr_proc.poll() is not None:
        sys.exit(ocr_proc.returncode or 1)
    try:
        with urllib.request.urlopen(health, timeout=2) as resp:
            if resp.status == 200:
                break
    except Exception:
        time.sleep(1)
else:
    print("OCR sidecar did not become ready", flush=True)
    ocr_proc.terminate()
    sys.exit(1)

os.environ["OCR_UPSTREAM"] = f"http://127.0.0.1:{ocr_port}"

print(
    f"titlextractor listening on 0.0.0.0:{port} (workers={workers}, threads={threads})",
    flush=True,
)

os.execvp(
    gunicorn_path,
    [
        gunicorn_path,
        "--bind",
        f"0.0.0.0:{port}",
        "--workers",
        workers,
        "--worker-class",
        "gthread",
        "--threads",
        threads,
        "--timeout",
        timeout,
        "--graceful-timeout",
        "30",
        "--forwarded-allow-ips",
        "*",
        "--access-logfile",
        "-",
        "--error-logfile",
        "-",
        "app:app",
    ],
)

sys.exit(1)
