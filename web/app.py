r"""
Server Web FastAPI + WebSocket untuk Deteksi Kata SIBI (Perbandingan 2 Model Terbaik).

Jalankan dari root proyek:
  .\.venv\Scripts\python.exe web/app.py
atau:
  .\.venv\Scripts\uvicorn.exe web.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

WEB_DIR = Path(__file__).resolve().parent
BASE_DIR = WEB_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from web.inference import DualModelEngine, RealtimeSession

engine: DualModelEngine | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    print("[SIBI Web] Memuat model ensemble 4 kategori SIBI (Kata, Imbuhan, Alfabet, Angka)...")
    device_pref = os.environ.get("SIBI_DEVICE", "auto")
    engine = DualModelEngine(device_str=device_pref)
    meta = engine.metadata()
    summary = {
        tk: [m["run_name"] for m in tv["models"]]
        for tk, tv in meta["tasks"].items()
    }
    print(f"[SIBI Web] Siap! Device={meta['device']} | Tasks={summary}")
    yield
    print("[SIBI Web] Server dihentikan.")


app = FastAPI(title="Deteksi SIBI (Kata, Imbuhan, Alfabet, & Angka) — Perbandingan Model Terbaik", lifespan=lifespan)

STATIC_DIR = WEB_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
async def get_info():
    if engine is None:
        raise HTTPException(status_code=503, detail="Model belum selesai dimuat.")
    return engine.metadata()


@app.post("/api/predict")
async def predict_video(
    file: UploadFile = File(...),
    mirror: bool = Form(False),
    task: str = Form("kata"),
):
    if engine is None:
        raise HTTPException(status_code=503, detail="Model belum selesai dimuat.")
    if task not in engine.tasks:
        raise HTTPException(status_code=400, detail=f"Mode tugas tidak dikenal: {task}")

    suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"Format file tidak didukung: {suffix}")

    tmp_path: Path | None = None
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="File video kosong.")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        result = await run_in_threadpool(engine.predict_video_file, tmp_path, mirror, task)
        result["filename"] = file.filename
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses video: {exc}") from exc
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@app.websocket("/ws/realtime")
async def ws_realtime(websocket: WebSocket):
    if engine is None:
        await websocket.close(code=1013, reason="Model belum siap")
        return

    await websocket.accept()
    session = await asyncio.to_thread(RealtimeSession, engine)
    try:
        await websocket.send_json({"type": "ready", "info": engine.metadata()})
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text") is not None:
                try:
                    payload = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                mtype = payload.get("type")
                if mtype == "config":
                    session.update_config(payload)
                    await websocket.send_json(
                        {
                            "type": "config_ack",
                            "task": session.task,
                            "mode": session.mode,
                            "conf_threshold": session.conf_threshold,
                            "mirror": session.mirror,
                            "commit_source": session.commit_source,
                            "tracking_profile": session.tracking_profile,
                        }
                    )
                elif mtype == "reset":
                    session.reset_buffers()
                    await websocket.send_json({"type": "reset_ack"})
                elif mtype == "manual_record":
                    n_f = int(payload.get("target_frames", 36))
                    session.start_manual_record(n_f)
                    await websocket.send_json({"type": "manual_record_ack", "target_frames": n_f})
                continue

            raw_bytes = msg.get("bytes")
            if raw_bytes:
                res = await asyncio.to_thread(session.process_jpeg, raw_bytes)
                await websocket.send_json(res)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        session.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web.app:app", host="127.0.0.1", port=8000, reload=False)
