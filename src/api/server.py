import base64
import io
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
from typing import Any, Dict, Optional, Tuple

import av
import numpy as np
import scipy.signal as signal
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.efm.ledger import SQLiteAuditLedger
from src.pipeline.safety_trigger_engine import SafetyTriggerEngine
from src.pipeline.voice_note_processor import VoiceNoteProcessor


class TamperRequest(BaseModel):
    record_id: Optional[int] = None
    field: str = "latitude"
    value: Optional[Any] = None


def _decode_with_pyav(raw_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode M4A/3GP/AAC/MP4/OGG/WebM/MP3 containers directly from memory via PyAV."""
    bio = io.BytesIO(raw_bytes)
    with av.open(bio) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found inside container.")
        in_sr = int(audio_stream.rate or 16000)
        chunks = []
        for frame in container.decode(audio_stream):
            arr = frame.to_ndarray()
            if np.issubdtype(arr.dtype, np.integer):
                arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
            else:
                arr = arr.astype(np.float32)

            if frame.format.is_planar:
                if arr.ndim == 2 and arr.shape[0] > 1:
                    mono = np.mean(arr, axis=0)
                else:
                    mono = arr.reshape(-1)
            else:
                n_ch = len(frame.layout.channels) if getattr(frame, "layout", None) else 1
                flat = arr.reshape(-1)
                if n_ch > 1:
                    usable = (len(flat) // n_ch) * n_ch
                    mono = flat[:usable].reshape(-1, n_ch).mean(axis=1)
                else:
                    mono = flat
            if len(mono) > 0:
                chunks.append(mono)
            if frame.sample_rate:
                in_sr = int(frame.sample_rate)

        if not chunks:
            raise ValueError("Decoded 0 audio samples from container.")
        return np.concatenate(chunks).astype(np.float32), in_sr


def _decode_with_ffmpeg(raw_bytes: bytes, ext: str = ".m4a", target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Fallback decoder using system ffmpeg for containers requiring seekable disk input."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    safe_ext = ext if ext.startswith(".") and len(ext) <= 8 else ".bin"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=safe_ext, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-i",
                tmp_path,
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "pipe:1",
            ],
            capture_output=True,
            timeout=15,
            check=True,
        )
        audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        if len(audio) == 0:
            raise ValueError("ffmpeg returned 0 audio samples.")
        return audio, target_sr
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _decode_raw_or_container_audio(
    raw_bytes: bytes,
    declared_sr: int = 16000,
    target_sr: int = 16000,
    pcm_format: str = "int16",
    filename: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    Decodes an audio byte payload (WAV/M4A/3GP/AAC/FLAC/OGG/WebM/MP3 OR raw PCM16/float32 bytes)
    into a 16 kHz float32 mono numpy array via resample_poly.
    """
    if not raw_bytes:
        raise ValueError("Empty audio bytes payload.")

    ext = os.path.splitext(filename or "")[1].lower()
    is_adts_aac = len(raw_bytes) >= 2 and raw_bytes[0] == 0xFF and (raw_bytes[1] & 0xF6) == 0xF0
    is_container = (
        raw_bytes[:4] == b"RIFF"
        or raw_bytes[:4] == b"fLaC"
        or raw_bytes[:4] == b"OggS"
        or b"ftyp" in raw_bytes[:16]
        or raw_bytes[:3] == b"ID3"
        or raw_bytes[:4] == b"\x1aE\xdf\xa3"
        or raw_bytes[:5] == b"#!AMR"
        or is_adts_aac
        or ext in {".wav", ".m4a", ".3gp", ".mp4", ".aac", ".flac", ".ogg", ".webm", ".mp3", ".amr"}
    )
    if is_container:
        try:
            bio = io.BytesIO(raw_bytes)
            arr, sr = sf.read(bio, dtype="float32")
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=0 if arr.shape[0] <= arr.shape[1] else 1)
            audio, in_sr = arr, int(sr)
        except Exception:
            try:
                audio, in_sr = _decode_with_pyav(raw_bytes)
            except Exception:
                audio, in_sr = _decode_with_ffmpeg(raw_bytes, ext=ext or ".m4a", target_sr=target_sr)
    else:
        # Raw PCM fallback: try soundfile first, then raw int16/float32 bytes
        try:
            bio = io.BytesIO(raw_bytes)
            audio, in_sr = sf.read(bio, dtype="float32")
            audio = np.asarray(audio, dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=0 if audio.shape[0] <= audio.shape[1] else 1)
        except Exception:
            in_sr = int(declared_sr or 16000)
            if pcm_format == "float32" and len(raw_bytes) % 4 == 0:
                audio = np.frombuffer(raw_bytes, dtype=np.float32).copy()
            else:
                usable = (len(raw_bytes) // 2) * 2
                audio = np.frombuffer(raw_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0

    if in_sr != target_sr and len(audio) > 0:
        g = math.gcd(int(in_sr), target_sr)
        audio = signal.resample_poly(audio, target_sr // g, int(in_sr) // g).astype(np.float32)

    audio = np.clip(np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)
    return audio, target_sr


def create_app(db_path: Optional[str] = None) -> FastAPI:
    """
    Factory creating the SANATAN KALKI - Acoustic Truth FastAPI + WebSocket Mobile Bridge.
    """
    resolved_db = db_path or os.path.join("exports", "logs", "audit_ledger.db")

    api = FastAPI(
        title="SANATAN KALKI - Acoustic Truth Mobile API",
        version="3.1.0",
        description="Real-time circular RAM ring buffer, 3-layer safety triggers, priority BNEM, and GPS HMAC SQLite ledger.",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Shared model instance (zero duplicate model weights across connected clients)
    shared_processor = VoiceNoteProcessor(sample_rate=16000, ledger_path=resolved_db)
    # Initialize SQLite WAL schema upfront
    SQLiteAuditLedger(db_path=resolved_db)

    engines_lock = threading.Lock()
    user_engines: Dict[str, SafetyTriggerEngine] = {}

    def get_engine(user_id: str) -> SafetyTriggerEngine:
        with engines_lock:
            if user_id not in user_engines:
                user_engines[user_id] = SafetyTriggerEngine(
                    processor=shared_processor,
                    sample_rate=16000,
                    ring_seconds=10.0,
                    ledger_path=resolved_db,
                )
            return user_engines[user_id]

    api.state.get_engine = get_engine
    api.state.db_path = resolved_db

    @api.get("/health")
    def health() -> Dict[str, Any]:
        models_dir = os.path.join("exports", "models")
        model_sizes_kb: Dict[str, float] = {}
        if os.path.exists(models_dir):
            for fname in os.listdir(models_dir):
                fpath = os.path.join(models_dir, fname)
                if os.path.isfile(fpath) and (fname.endswith(".tflite") or fname.endswith(".onnx")):
                    model_sizes_kb[fname] = round(os.path.getsize(fpath) / 1024.0, 2)

        wal_mode = "unknown"
        try:
            conn = sqlite3.connect(resolved_db, timeout=5.0)
            wal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            conn.close()
        except Exception:
            pass

        with engines_lock:
            active_users = list(user_engines.keys())
            total_buffer_kb = round(sum(eng.buffer_kb for eng in user_engines.values()), 2)

        return {
            "status": "online",
            "version": "3.1.0",
            "model_sizes_kb": model_sizes_kb,
            "active_users": active_users,
            "active_engine_count": len(active_users),
            "buffer_capacity_per_user_kb": 625.0,
            "total_buffer_kb": total_buffer_kb,
            "wal_mode": wal_mode,
            "db_path": resolved_db,
        }

    @api.post("/api/analyze-chunk")
    async def analyze_chunk(request: Request) -> Dict[str, Any]:
        """
        Accepts either multipart/form-data (`file` + metadata form fields) or application/json
        (`audio_b64`, `sample_rate`, `user_id`, `latitude`, `longitude`, `location_accuracy_m`,
        `force_sos`, `ambient_gain_db`, `speech_suppression`, `always_enhance_bg`).
        """
        content_type = request.headers.get("content-type", "").lower()

        def _opt_float(val: Any) -> Optional[float]:
            if val is None or val == "":
                return None
            return float(val)

        def _bool(val: Any, default: bool = False) -> bool:
            if val is None:
                return default
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("1", "true", "yes", "on")

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None:
                raise HTTPException(status_code=400, detail="Missing 'file' field in multipart upload.")
            raw_bytes = await upload.read()
            filename = getattr(upload, "filename", None)
            user_id = str(form.get("user_id") or "mobile_user")
            in_sr = int(form.get("sample_rate") or 16000)
            pcm_fmt = str(form.get("pcm_format") or "int16")
            lat = _opt_float(form.get("latitude"))
            lon = _opt_float(form.get("longitude"))
            acc = _opt_float(form.get("location_accuracy_m"))
            force_sos = _bool(form.get("force_sos"), False)
            ambient_gain_db = float(form.get("ambient_gain_db") or 12.0)
            speech_suppression = float(form.get("speech_suppression") or 0.85)
            always_enhance_bg = _bool(form.get("always_enhance_bg"), False)
            log_periodic = _bool(form.get("log_periodic"), False)
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid request body: {exc}")
            b64 = body.get("audio_b64")
            if not b64:
                raise HTTPException(status_code=400, detail="Missing 'audio_b64' in JSON payload.")
            try:
                raw_bytes = base64.b64decode(b64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")
            filename = body.get("filename")
            user_id = str(body.get("user_id") or "mobile_user")
            in_sr = int(body.get("sample_rate") or 16000)
            pcm_fmt = str(body.get("pcm_format") or "int16")
            lat = _opt_float(body.get("latitude"))
            lon = _opt_float(body.get("longitude"))
            acc = _opt_float(body.get("location_accuracy_m") if "location_accuracy_m" in body else body.get("accuracy"))
            force_sos = _bool(body.get("force_sos"), False)
            ambient_gain_db = float(body.get("ambient_gain_db") if body.get("ambient_gain_db") is not None else 12.0)
            speech_suppression = float(body.get("speech_suppression") if body.get("speech_suppression") is not None else 0.85)
            always_enhance_bg = _bool(body.get("always_enhance_bg"), False)
            log_periodic = _bool(body.get("log_periodic"), False)

        try:
            audio_16k, _ = _decode_raw_or_container_audio(
                raw_bytes,
                declared_sr=in_sr,
                target_sr=16000,
                pcm_format=pcm_fmt,
                filename=filename,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Audio decoding failed: {exc}")

        engine = get_engine(user_id)
        return engine.process_chunk(
            audio_chunk=audio_16k,
            sample_rate=16000,
            user_id=user_id,
            latitude=lat,
            longitude=lon,
            location_accuracy_m=acc,
            force_sos=force_sos,
            ambient_gain_db=ambient_gain_db,
            speech_suppression=speech_suppression,
            always_enhance_bg=always_enhance_bg,
            log_periodic=log_periodic,
        )

    @api.websocket("/ws/live-monitor/{user_id}")
    async def ws_live_monitor(websocket: WebSocket, user_id: str):
        """
        Real-time bidirectional WebSocket streaming endpoint for mobile audio chunks.
        Receives JSON frames `{audio_b64, sample_rate, latitude, longitude, accuracy, force_sos}`
        and pushes back live classification, trigger state, and enhanced background preview.
        """
        await websocket.accept()
        engine = get_engine(user_id)
        try:
            while True:
                msg = await websocket.receive_json()
                b64 = msg.get("audio_b64")
                if not b64:
                    await websocket.send_json({"error": "Missing audio_b64"})
                    continue

                raw_bytes = base64.b64decode(b64)
                in_sr = int(msg.get("sample_rate") or 16000)
                pcm_fmt = str(msg.get("pcm_format") or "int16")
                audio_16k, _ = _decode_raw_or_container_audio(
                    raw_bytes,
                    declared_sr=in_sr,
                    target_sr=16000,
                    pcm_format=pcm_fmt,
                    filename=msg.get("filename"),
                )

                res = engine.process_chunk(
                    audio_chunk=audio_16k,
                    sample_rate=16000,
                    user_id=user_id,
                    latitude=float(msg["latitude"]) if msg.get("latitude") is not None else None,
                    longitude=float(msg["longitude"]) if msg.get("longitude") is not None else None,
                    location_accuracy_m=float(msg["accuracy"]) if msg.get("accuracy") is not None else None,
                    force_sos=bool(msg.get("force_sos", False)),
                    ambient_gain_db=float(msg.get("ambient_gain_db", 12.0)),
                    speech_suppression=float(msg.get("speech_suppression", 0.85)),
                    always_enhance_bg=bool(msg.get("always_enhance_bg", False)),
                    log_periodic=bool(msg.get("log_periodic", False)),
                )
                await websocket.send_json(res)
        except WebSocketDisconnect:
            pass

    @api.get("/api/logs/{user_id}")
    def get_user_logs(user_id: str) -> Dict[str, Any]:
        ledger = SQLiteAuditLedger(db_path=resolved_db)
        records = ledger.get_all_records(user_id=user_id)
        chain_valid, err_msg = ledger.verify_chain(user_id=user_id)
        return {
            "user_id": user_id,
            "count": len(records),
            "chain_valid": chain_valid,
            "error": err_msg,
            "records": records,
        }

    @api.post("/api/logs/{user_id}/verify")
    def verify_user_logs(user_id: str) -> Dict[str, Any]:
        ledger = SQLiteAuditLedger(db_path=resolved_db)
        records = ledger.get_all_records(user_id=user_id)
        chain_valid, err_msg = ledger.verify_chain(user_id=user_id)
        return {
            "user_id": user_id,
            "chain_valid": chain_valid,
            "error": err_msg,
            "total_records": len(records),
        }

    @api.post("/api/logs/{user_id}/simulate-tamper")
    def simulate_tamper(user_id: str, payload: Optional[TamperRequest] = None) -> Dict[str, Any]:
        """
        Demo endpoint mutating a stored SQLite row directly via SQL (bypassing HMAC signing)
        and returning cryptographic verification failure details.
        """
        req = payload or TamperRequest()
        allowed_fields = {"latitude", "longitude", "ambient_spl_db", "snr_db", "environment", "trigger_type", "risk_level"}
        if req.field not in allowed_fields:
            raise HTTPException(status_code=400, detail=f"Field '{req.field}' not in tamperable fields {sorted(allowed_fields)}.")

        ledger = SQLiteAuditLedger(db_path=resolved_db)
        records = ledger.get_all_records(user_id=user_id)
        if not records:
            raise HTTPException(status_code=404, detail=f"No ledger records found for user '{user_id}'.")

        target_id = req.record_id if req.record_id is not None else records[-1]["id"]
        target_rec = next((r for r in records if r["id"] == target_id), None)
        if target_rec is None:
            raise HTTPException(status_code=404, detail=f"Record id {target_id} not found for user '{user_id}'.")

        if req.value is not None:
            new_val = req.value
        elif req.field in ("latitude", "longitude"):
            cur = target_rec.get(req.field) or 18.4575
            new_val = round(float(cur) + 0.5432, 6)
        elif req.field in ("ambient_spl_db", "snr_db"):
            new_val = round(float(target_rec.get(req.field, 50.0)) + 15.0, 1)
        elif req.field == "environment":
            new_val = "STREET" if target_rec.get("environment") != "STREET" else "OFFICE"
        else:
            new_val = "TAMPERED"

        conn = sqlite3.connect(resolved_db, timeout=10.0)
        try:
            conn.execute(f"UPDATE forensic_logs SET {req.field} = ? WHERE id = ? AND user_id = ?", (new_val, target_id, user_id))
            conn.commit()
        finally:
            conn.close()

        chain_valid, err_msg = ledger.verify_chain(user_id=user_id)
        return {
            "user_id": user_id,
            "mutated_record_id": target_id,
            "mutated_field": req.field,
            "new_value": new_val,
            "chain_valid": chain_valid,
            "error": err_msg,
        }

    return api


app = create_app()
