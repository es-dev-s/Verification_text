"""
app.py

Flask entry point for multi-format text extraction (no Gemini).

POST /extract-text  — PDF / PNG / JPG / DOCX → raw_text + method + ocr_confidence
"""

import os
import sys
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_VENV_SITE = _ROOT / ".venv" / "Lib" / "site-packages"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.insert(0, str(_VENV_SITE))

from flask import Flask, Response, request, render_template, jsonify

from extractor.fast_extract import fast_extract_file

app = Flask(__name__)


_OCR_READY = threading.Event()


def _warm_ocr_blocking() -> None:
    """Load Paddle before this process accepts a scan.

    A background warm raced the first request and left the engine stuck
    (C++ traceback, no response). The fast-read process never calls this.
    """
    try:
        from extractor.ocr import warm_ocr_engine

        status = warm_ocr_engine()
        print(f"[ocr] warm {status}", flush=True)
        if not status.get("available"):
            print("[ocr] engine not available — refusing scans", flush=True)
            sys.exit(1)
        _OCR_READY.set()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[ocr] warm failed: {exc}", flush=True)
        sys.exit(1)


def _should_warm_ocr_here() -> bool:
    """
    Skip warm-up in the Flask debug reloader's parent process.

    ``python app.py`` runs with debug=True, so Werkzeug starts a watcher parent
    that never serves requests and re-spawns a child (WERKZEUG_RUN_MAIN=true)
    that does. Loading models in both doubled RAM and startup CPU.
    Gunicorn workers import this module as ``app`` and always warm up.
    """
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        return True
    return __name__ != "__main__"


def _runs_ocr_here() -> bool:
    """The public process only classifies and reads native text. Paddle stays in the sidecar."""
    if os.environ.get("OCR_UPSTREAM") and os.environ.get("OCR_SERVICE") != "1":
        return False
    return _should_warm_ocr_here()


if _runs_ocr_here():
    _warm_ocr_blocking()

for _stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(_stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".docx"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET", "HEAD"])
def health():
    if os.environ.get("OCR_SERVICE") == "1" and not _OCR_READY.is_set():
        return jsonify({"ok": False, "ocr": "loading"}), 503
    return jsonify({"ok": True})


@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin") or "*"
    response.headers["Access-Control-Allow-Origin"] = origin
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Vary"] = "Origin"
    return response


@app.route("/extract-text-fast", methods=["POST", "OPTIONS"])
def extract_text_fast():
    """Native PDF / DOCX. A scan returns needs_ocr and does not touch Paddle."""
    if request.method == "OPTIONS":
        return ("", 204)

    uploaded = request.files.get("file") or request.files.get("pdf")
    if not uploaded or uploaded.filename == "":
        return jsonify({"error": "No file uploaded", "ok": False}), 400

    original = uploaded.filename or "upload.bin"
    _, ext = os.path.splitext(original.lower())
    if ext not in ALLOWED_EXT:
        return jsonify({
            "ok": False,
            "error": "Accepted formats: PDF, PNG, JPG, DOCX",
        }), 400

    temp_name = f"{uuid.uuid4().hex}{ext}"
    temp_path = os.path.join(UPLOAD_DIR, temp_name)
    uploaded.save(temp_path)
    try:
        result = fast_extract_file(temp_path, filename=original)
        _safe_print(
            f"[extract-fast] {original} | method={result.get('method')} | "
            f"needs_ocr={result.get('needs_ocr')} | "
            f"chars={len(result.get('raw_text') or '')}"
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Extraction failed: {exc}"}), 400
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/extract-text", methods=["POST", "OPTIONS"])
def extract_text():
    if request.method == "OPTIONS":
        return ("", 204)
    upstream = os.environ.get("OCR_UPSTREAM", "").rstrip("/")
    if upstream and os.environ.get("OCR_SERVICE") != "1":
        return _proxy_ocr(upstream)

    uploaded = request.files.get("file") or request.files.get("pdf")
    if not uploaded or uploaded.filename == "":
        return jsonify({"error": "No file uploaded", "ok": False}), 400

    original = uploaded.filename or "upload.bin"
    _, ext = os.path.splitext(original.lower())
    if ext not in ALLOWED_EXT:
        return jsonify({
            "ok": False,
            "error": "Accepted formats: PDF, PNG, JPG, DOCX",
        }), 400

    temp_name = f"{uuid.uuid4().hex}{ext}"
    temp_path = os.path.join(UPLOAD_DIR, temp_name)
    uploaded.save(temp_path)

    try:
        from extractor.extract_any import extract_text_file

        result = extract_text_file(temp_path, filename=original)
        _safe_print(
            f"[extract-text] {original} | method={result.get('method')} | "
            f"chars={len(result.get('raw_text') or '')} | ok={result.get('ok')}"
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Extraction failed: {exc}"}), 400
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _proxy_ocr(upstream: str):
    """Forward a scan to the Paddle process. Waiting on that socket does not run OCR here."""
    req = urllib.request.Request(
        f"{upstream}/extract-text",
        data=request.get_data(),
        headers={"Content-Type": request.content_type or "application/octet-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = resp.read()
            return Response(body, status=resp.status, content_type="application/json")
    except urllib.error.HTTPError as exc:
        return Response(exc.read(), status=exc.code, content_type="application/json")
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Extractor HTTP 502 ({exc})"}), 502


def _safe_print(text: str) -> None:
    try:
        print(text)
        return
    except UnicodeEncodeError:
        pass
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    line = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
    print(line)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000") or "5000")
    app.run(host="0.0.0.0", port=port, debug=True)
