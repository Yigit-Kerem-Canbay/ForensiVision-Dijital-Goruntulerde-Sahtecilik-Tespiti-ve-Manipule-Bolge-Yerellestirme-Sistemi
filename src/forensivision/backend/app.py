"""
ForensiVision V5 — FastAPI Backend Uygulaması.

Uç Noktalar:
- `GET  /api/health`                   : Sunucu ve model durumu
- `POST /api/analyze`                  : Senkron görsel analizi
- `POST /api/analyze/stream`           : SSE (Server-Sent Events) canlı ilerlemeli analiz
- `GET  /api/history`                  : Geçmiş analizler + özet istatistikler
- `GET  /api/history/{record_id}`      : Tek analiz detayı
- `DELETE /api/history/{record_id}`    : Analiz kaydını ve görsellerini sil
- `GET  /api/assets/{record_id}/{fn}`  : Güvenli görsel çıktısı servisi
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from forensivision.backend.storage import AnalysisRepository, DEFAULT_STORAGE_DIR
from forensivision.backend.visuals import ALLOWED_ASSET_FILES, save_visual_bundle
from forensivision.fusion.v5_engine import (
    DEFAULT_V5_WEIGHTS,
    TIER_CONFIGS,
    ForensiVisionV5Engine,
    SensitivityMode,
)

MAX_UPLOAD_BYTES: int = 30 * 1024 * 1024  # 30 MB
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")

ALLOWED_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


def _validate_sensitivity(sensitivity: str) -> SensitivityMode:
    value = str(sensitivity).strip().lower()
    if value not in ("balanced", "strict"):
        raise HTTPException(
            status_code=400,
            detail="Geçersiz hassasiyet modu. Sadece 'balanced' veya 'strict' kabul edilir.",
        )
    return value  # type: ignore[return-value]


def _read_and_validate_upload(content: bytes) -> None:
    if not content:
        raise HTTPException(status_code=400, detail="Boş dosya yüklendi.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Dosya boyutu çok büyük (maksimum {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )


def _run_and_persist(
    engine: ForensiVisionV5Engine,
    repo: AnalysisRepository,
    content: bytes,
    filename: str,
    sensitivity: SensitivityMode,
    progress_callback: Any = None,
) -> dict[str, Any]:
    record_id = uuid.uuid4().hex
    result, image_bgr = engine.predict_bytes(
        image_bytes=content,
        sensitivity=sensitivity,
        progress_callback=progress_callback,
    )
    save_visual_bundle(repo.get_asset_dir(record_id), image_bgr, result)
    return repo.save_record(
        record_id=record_id,
        filename=filename,
        file_size_bytes=len(content),
        result=result,
    )


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    engine: ForensiVisionV5Engine | None = None,
    storage_dir: Path | None = None,
    weights_path: Path = DEFAULT_V5_WEIGHTS,
) -> FastAPI:
    """Yapılandırılmış FastAPI uygulama örneği oluşturur."""
    repo = AnalysisRepository(storage_dir=storage_dir or DEFAULT_STORAGE_DIR)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            fastapi_app.state.engine = engine
            fastapi_app.state.load_error = None
        else:
            try:
                fastapi_app.state.engine = ForensiVisionV5Engine.from_checkpoint(weights_path)
                fastapi_app.state.load_error = None
            except Exception as exc:
                fastapi_app.state.engine = None
                fastapi_app.state.load_error = str(exc)
        fastapi_app.state.repo = repo
        yield

    fastapi_app = FastAPI(
        title="ForensiVision V5 API",
        description="Dijital Görüntülerde Sahtecilik Tespiti ve Manipüle Bölge Yerelleştirme Servisi",
        version="5.0.0",
        lifespan=lifespan,
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/api/health")
    async def health() -> dict[str, Any]:
        loaded_engine: ForensiVisionV5Engine | None = fastapi_app.state.engine
        return {
            "status": "ok" if loaded_engine is not None else "degraded",
            "model_loaded": loaded_engine is not None,
            "load_error": fastapi_app.state.load_error,
            "device": str(loaded_engine.device) if loaded_engine is not None else None,
            "model_version": "ForensiVision V5",
            "tiers": TIER_CONFIGS,
        }

    @fastapi_app.post("/api/analyze")
    async def analyze(
        file: UploadFile = File(...),
        sensitivity: str = Form("balanced"),
    ) -> dict[str, Any]:
        loaded_engine: ForensiVisionV5Engine | None = fastapi_app.state.engine
        if loaded_engine is None:
            raise HTTPException(status_code=503, detail="ForensiVision V5 modeli henüz yüklenmedi.")
        sens = _validate_sensitivity(sensitivity)
        content = await file.read()
        _read_and_validate_upload(content)
        filename = file.filename or "upload.jpg"

        try:
            record = await run_in_threadpool(
                _run_and_persist,
                loaded_engine,
                fastapi_app.state.repo,
                content,
                filename,
                sens,
                None,
            )
            return record
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.post("/api/analyze/stream")
    async def analyze_stream(
        file: UploadFile = File(...),
        sensitivity: str = Form("balanced"),
    ) -> StreamingResponse:
        loaded_engine: ForensiVisionV5Engine | None = fastapi_app.state.engine
        if loaded_engine is None:
            raise HTTPException(status_code=503, detail="ForensiVision V5 modeli henüz yüklenmedi.")
        sens = _validate_sensitivity(sensitivity)
        content = await file.read()
        _read_and_validate_upload(content)
        filename = file.filename or "upload.jpg"

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def on_progress(step: int, total: int, label: str) -> None:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "progress", "step": step, "total": total, "label": label},
            )

        async def worker() -> None:
            try:
                record = await asyncio.to_thread(
                    _run_and_persist,
                    loaded_engine,
                    fastapi_app.state.repo,
                    content,
                    filename,
                    sens,
                    on_progress,
                )
                await queue.put({"type": "complete", "result": record})
            except Exception as exc:
                await queue.put({"type": "error", "message": str(exc)})
            finally:
                await queue.put(None)

        async def event_generator() -> AsyncIterator[str]:
            task = asyncio.create_task(worker())
            try:
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield _sse_event(event)
            finally:
                await task

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @fastapi_app.get("/api/history")
    async def list_history(limit: int = 50, offset: int = 0) -> dict[str, Any]:
        active_repo: AnalysisRepository = fastapi_app.state.repo
        return {
            "items": active_repo.list_records(limit=limit, offset=offset),
            "stats": active_repo.get_stats(),
        }

    @fastapi_app.get("/api/history/{record_id}")
    async def get_history_item(record_id: str) -> dict[str, Any]:
        if not _RECORD_ID_RE.match(record_id):
            raise HTTPException(status_code=400, detail="Geçersiz kayıt kimliği.")
        record = fastapi_app.state.repo.get_record(record_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Analiz kaydı bulunamadı.")
        return record

    @fastapi_app.delete("/api/history/{record_id}")
    async def delete_history_item(record_id: str) -> dict[str, Any]:
        if not _RECORD_ID_RE.match(record_id):
            raise HTTPException(status_code=400, detail="Geçersiz kayıt kimliği.")
        deleted = fastapi_app.state.repo.delete_record(record_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Silinecek analiz kaydı bulunamadı.")
        return {"deleted": True, "id": record_id}

    @fastapi_app.get("/api/assets/{record_id}/{filename}")
    async def get_asset(record_id: str, filename: str) -> FileResponse:
        if not _RECORD_ID_RE.match(record_id):
            raise HTTPException(status_code=400, detail="Geçersiz kayıt kimliği.")
        if filename not in ALLOWED_ASSET_FILES:
            raise HTTPException(status_code=400, detail="İzin verilmeyen dosya adı.")
        asset_path = fastapi_app.state.repo.get_asset_dir(record_id) / filename
        if not asset_path.is_file():
            raise HTTPException(status_code=404, detail="Görsel dosyası bulunamadı.")
        return FileResponse(str(asset_path))

    return fastapi_app


app = create_app()
