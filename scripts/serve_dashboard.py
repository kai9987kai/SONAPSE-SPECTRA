"""Local FastAPI Observatory Server & Static Bundle Exporter (`python scripts/serve_dashboard.py`).

Serves `dashboard/` alongside real measured experimental JSON artifacts in `results/`.
Use `--export-static` to embed the latest measured `primary_summary.json` and `live_traces.json`
into `dashboard/measured_data.js` so `dashboard/index.html` also works offline via `file://`!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
DASH_DIR = ROOT / "dashboard"
RESULTS_DIR = ROOT / "results"


def export_embedded_data_js() -> Path:
    summary = json.loads((RESULTS_DIR / "primary_summary.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "primary_summary.json").exists() else {}
    traces = json.loads((RESULTS_DIR / "telemetry" / "live_traces.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "telemetry" / "live_traces.json").exists() else {}
    sup = json.loads((RESULTS_DIR / "supervision" / "ai_supervision_evaluation.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "supervision" / "ai_supervision_evaluation.json").exists() else {}

    bundle = {
        "primary_summary": summary,
        "live_traces": traces,
        "ai_supervision": sup,
    }
    out_js = DASH_DIR / "measured_data.js"
    out_js.write_text("window.SONAPSE_SPECTRA_DATA = " + json.dumps(bundle) + ";\n", encoding="utf-8")
    return out_js


def create_app() -> FastAPI:
    app = FastAPI(title="SONAPSE-SPECTRA Observatory")

    @app.get("/api/summary")
    def get_summary():
        p = RESULTS_DIR / "primary_summary.json"
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {})

    @app.get("/api/traces")
    def get_traces():
        p = RESULTS_DIR / "telemetry" / "live_traces.json"
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {})

    @app.get("/")
    def root_index():
        return FileResponse(DASH_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(DASH_DIR)), name="dashboard")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="SONAPSE-SPECTRA Dashboard Server & Static Exporter")
    parser.add_argument("--export-static", action="store_true", help="Bundle measured JSON results into dashboard/measured_data.js")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    out_js = export_embedded_data_js()
    if args.export_static:
        print(json.dumps({"status": "exported", "measured_data_js": str(out_js)}, indent=2))
        return

    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
