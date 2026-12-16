import base64
import io
import sqlite3
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from src.api.server import create_app
from src.efm.ledger import SQLiteAuditLedger
from src.pipeline.safety_trigger_engine import SafetyTriggerEngine
from src.pipeline.voice_note_processor import VoiceNoteProcessor


def _wav_bytes(sig: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(sig, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.getvalue()


def test_circular_ring_buffer_60s_cap_in_ram(tmp_path):
    """
    Feeds 60 seconds of continuous 16 kHz audio in 1.0s chunks into SafetyTriggerEngine
    and verifies the circular RAM ring buffer remains strictly capped at 10.0s (160,000 samples / ~625 KB).
    """
    sr = 16000
    db_path = str(tmp_path / "ring_cap.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_path)
    engine = SafetyTriggerEngine(processor=processor, sample_rate=sr, ring_seconds=10.0, ledger_path=db_path)

    for sec in range(60):
        # Tag each second with unique small amplitude value so overwrite order is verified
        chunk = np.full(sr, 0.001 * ((sec % 50) + 1), dtype=np.float32)
        engine.append_audio(chunk)

    assert engine.buffer_kb <= 640.0
    assert engine.valid_seconds == 10.0

    # Requesting 20s returns strictly 10s (160,000 samples)
    max_slice = engine.get_lookback_slice(20.0)
    assert len(max_slice) == 160000

    # Requesting 5s returns exact 5s (80,000 samples) matching newest appended chunk at tail
    lookback_5s = engine.get_lookback_slice(5.0)
    assert len(lookback_5s) == 80000
    assert float(lookback_5s[-1]) == pytest.approx(0.001 * ((59 % 50) + 1), abs=1e-5)


def test_scenario_a_silent_panic_impulse_trigger_and_bnem(tmp_path):
    """
    Scenario A (Silent Panic):
      - Feeds 3.0s quiet baseline followed by a sudden 0 dBFS non-speech impulse/scream burst.
      - Verifies ACOUSTIC_DISTRESS + HIGH risk fires even when VAD == False.
      - Verifies priority BNEM execution returns valid enhanced_background_wav_b64 in transient RAM.
    """
    sr = 16000
    rng = np.random.default_rng(77)
    db_path = str(tmp_path / "panic.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_path)
    engine = SafetyTriggerEngine(processor=processor, sample_rate=sr, ledger_path=db_path)

    # 3 seconds of -48 dBFS quiet baseline
    for _ in range(3):
        quiet = rng.normal(0.0, 0.004, size=sr).astype(np.float32)
        engine.process_chunk(quiet, sample_rate=sr, user_id="panic_user", latitude=18.4575, longitude=73.8508)

    # Sudden 0 dBFS non-speech impulse/bang burst (VAD == False, peak ~ 0.98)
    blast = rng.normal(0.0, 0.004, size=sr).astype(np.float32)
    blast[2000:5500] = np.clip(rng.normal(0.0, 0.55, size=3500), -0.98, 0.98).astype(np.float32)
    blast[2500] = 0.98

    res = engine.process_chunk(
        blast,
        sample_rate=sr,
        user_id="panic_user",
        latitude=18.4575,
        longitude=73.8508,
        location_accuracy_m=8.5,
    )

    assert res["triggered"] is True
    assert res["trigger_type"] == "ACOUSTIC_DISTRESS"
    assert res["risk_level"] == "HIGH"
    assert res["ledger_entry_id"] is not None
    assert res["hmac_signature"]
    assert res["enhanced_background_wav_b64"] is not None

    decoded_wav = base64.b64decode(res["enhanced_background_wav_b64"])
    assert decoded_wav[:4] == b"RIFF"
    audio_out, dec_sr = sf.read(io.BytesIO(decoded_wav), dtype="float32")
    assert dec_sr == sr
    assert len(audio_out) == int(4.0 * sr)  # 4s stored in ring buffer at trigger moment


def test_scenario_b_mid_meeting_unmute_speech_onset(tmp_path):
    """
    Scenario B (Mid-Meeting Unmute):
      - Feeds 4 seconds of silence (-50 dBFS), followed by normal harmonic speech onset.
      - Verifies SPEECH_ONSET fires immediately with GPS logging in SQLite WAL.
    """
    sr = 16000
    rng = np.random.default_rng(101)
    db_path = str(tmp_path / "unmute.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_path)
    engine = SafetyTriggerEngine(processor=processor, sample_rate=sr, ledger_path=db_path)

    for _ in range(4):
        sil = rng.normal(0.0, 0.003, size=sr).astype(np.float32)
        r0 = engine.process_chunk(sil, sample_rate=sr, user_id="meeting_user", latitude=18.4575, longitude=73.8508)
        assert r0["vad_active"] is False

    # Normal harmonic speech (peaks ~ 0.25, no 0 dBFS panic blast)
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    prosody = 2.0 * np.pi * 190.0 * t - (12.0 / 2.0) * np.cos(2.0 * np.pi * 2.0 * t)
    speech = (0.14 * np.sin(prosody) + 0.08 * np.sin(2.0 * prosody) + 0.04 * np.sin(3.0 * prosody)).astype(np.float32)

    res = engine.process_chunk(
        speech,
        sample_rate=sr,
        user_id="meeting_user",
        latitude=18.4575,
        longitude=73.8508,
        location_accuracy_m=10.0,
    )
    assert res["vad_active"] is True
    assert res["triggered"] is True
    assert res["trigger_type"] == "SPEECH_ONSET"
    assert res["ledger_entry_id"] is not None

    ledger = SQLiteAuditLedger(db_path=db_path)
    recs = ledger.get_all_records(user_id="meeting_user")
    assert len(recs) == 1
    assert recs[0]["latitude"] == pytest.approx(18.4575, abs=1e-5)
    assert recs[0]["longitude"] == pytest.approx(73.8508, abs=1e-5)
    assert recs[0]["trigger_type"] == "SPEECH_ONSET"
    assert ledger.verify_chain(user_id="meeting_user") == (True, None)


def test_scenario_c_context_shift_and_gps_sql_tamper_detection(tmp_path):
    """
    Scenario C (Context Shift + GPS Tamper + Zero-Voice Enforcement):
      - Logs GPS coordinates (18.4575, 73.8508), mutates latitude directly via SQL UPDATE,
        and asserts verify_chain() immediately catches the GPS tampering.
    """
    db_path = str(tmp_path / "gps_tamper.db")
    ledger = SQLiteAuditLedger(db_path=db_path)

    # Zero-Voice policy still blocks audio_b64 / pcm_bytes
    with pytest.raises(ValueError):
        ledger.create_record(user_id="gps_user", latitude=18.4575, longitude=73.8508, audio_b64="ZmFrZQ==")

    ledger.create_record(
        user_id="gps_user",
        environment="QUIET_INDOOR",
        confidence=0.95,
        ambient_spl_db=38.0,
        snr_db=15.0,
        vocal_activity_ratio=0.12,
        latitude=18.4575,
        longitude=73.8508,
        location_accuracy_m=5.0,
        trigger_type="CONTEXT_SHIFT",
        risk_level="MEDIUM",
        status_flag="SAFETY_CONTEXT_SHIFT_MEDIUM",
    )
    assert ledger.verify_chain(user_id="gps_user") == (True, None)

    # Mutate latitude via raw SQL without re-signing HMAC
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE forensic_logs SET latitude = 19.0760 WHERE user_id = 'gps_user'")
    conn.commit()
    conn.close()

    valid, err = ledger.verify_chain(user_id="gps_user")
    assert valid is False
    assert "HMAC signature mismatch" in err


def test_fastapi_endpoints_and_websocket_mobile_bridge(tmp_path):
    """
    Verifies FastAPI mobile bridge via TestClient:
      - GET /health
      - POST /api/analyze-chunk (JSON base64 + MANUAL_SOS + Multipart WAV @ 48 kHz)
      - WS /ws/live-monitor/test_user
      - GET /api/logs/test_user, POST /api/logs/test_user/verify, POST /api/logs/test_user/simulate-tamper
    """
    db_path = str(tmp_path / "fastapi_mobile.db")
    app = create_app(db_path=db_path)
    client = TestClient(app)

    # 1. Health endpoint
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h_json = r_health.json()
    assert h_json["status"] == "online"
    assert h_json["wal_mode"].lower() == "wal"

    # 2. JSON analyze-chunk with Manual SOS + 16 kHz WAV b64
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    quiet_sig = (0.005 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)
    b64_wav = base64.b64encode(_wav_bytes(quiet_sig, sr=sr)).decode("ascii")

    r_post = client.post(
        "/api/analyze-chunk",
        json={
            "audio_b64": b64_wav,
            "sample_rate": sr,
            "user_id": "test_user",
            "latitude": 18.4575,
            "longitude": 73.8508,
            "location_accuracy_m": 6.0,
            "force_sos": True,
        },
    )
    assert r_post.status_code == 200
    p_json = r_post.json()
    assert p_json["triggered"] is True
    assert p_json["trigger_type"] == "MANUAL_SOS"
    assert p_json["risk_level"] == "HIGH"
    assert p_json["buffer_kb"] <= 640.0
    assert p_json["enhanced_background_wav_b64"] is not None

    # 3. Multipart upload @ 48 kHz (resample_poly test)
    sr_48 = 48000
    sig_48 = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0.0, 1.0, sr_48, endpoint=False))).astype(np.float32)
    r_multi = client.post(
        "/api/analyze-chunk",
        files={"file": ("mobile_chunk.wav", _wav_bytes(sig_48, sr=sr_48), "audio/wav")},
        data={
            "user_id": "test_user",
            "sample_rate": "48000",
            "latitude": "18.4575",
            "longitude": "73.8508",
        },
    )
    assert r_multi.status_code == 200
    assert r_multi.json()["vad_active"] is True

    # 4. WebSocket streaming /ws/live-monitor/test_user
    with client.websocket_connect("/ws/live-monitor/test_user") as ws:
        ws.send_json(
            {
                "audio_b64": b64_wav,
                "sample_rate": 16000,
                "latitude": 18.4575,
                "longitude": 73.8508,
                "accuracy": 7.0,
                "force_sos": False,
                "always_enhance_bg": True,
            }
        )
        ws_res = ws.receive_json()
        assert "environment" in ws_res
        assert "risk_level" in ws_res
        assert ws_res["enhanced_background_wav_b64"] is not None

    # 5. Logs & Verification & Tamper simulation endpoints
    r_logs = client.get("/api/logs/test_user")
    assert r_logs.status_code == 200
    logs_data = r_logs.json()
    assert logs_data["chain_valid"] is True
    assert logs_data["count"] >= 1

    r_ver = client.post("/api/logs/test_user/verify")
    assert r_ver.status_code == 200
    assert r_ver.json()["chain_valid"] is True

    r_tamper = client.post("/api/logs/test_user/simulate-tamper", json={"field": "latitude"})
    assert r_tamper.status_code == 200
    t_json = r_tamper.json()
    assert t_json["chain_valid"] is False
    assert "HMAC" in t_json["error"]
