import base64
import io
import sqlite3
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from src.api.server import create_app
from src.efm.ledger import SQLiteAuditLedger
from src.efm.model import SCENE_CLASSES


def _to_wav_b64(sig: np.ndarray, sr: int = 16000) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.clip(sig, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_e2e_1_background_noise_enhancement_priority(tmp_path):
    """
    Test 1 — Background Noise Enhancement Priority:
      - Sends mixed noisy speech clip (16 kHz) to POST /api/analyze-chunk with force_sos=True.
      - Decodes enhanced_background_wav_b64, verifies valid 16 kHz PCM WAV and <= -1.0 dBFS peak.
      - Confirms foreground speech burst is suppressed while ambient background energy ratio is boosted.
    """
    sr = 16000
    rng = np.random.default_rng(314)
    duration_s = 2.0
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)

    # Foreground harmonic speech in 0.2s..1.1s, pure ambient pause in 1.3s..1.9s
    speech = np.zeros(n, dtype=np.float32)
    i0, i1 = int(0.2 * sr), int(1.1 * sr)
    seg_t = t[: i1 - i0]
    prosody = 2.0 * np.pi * 185.0 * seg_t - (14.0 / 2.0) * np.cos(2.0 * np.pi * 2.0 * seg_t)
    speech[i0:i1] = (
        (0.32 * np.sin(prosody) + 0.22 * np.sin(2.0 * prosody) + 0.12 * np.sin(3.0 * prosody))
        * np.hanning(len(seg_t))
    ).astype(np.float32)

    ambient = (0.025 * rng.normal(0.0, 1.0, size=n) + 0.015 * np.sin(2.0 * np.pi * 1900.0 * t)).astype(np.float32)
    mix = (speech + ambient).astype(np.float32)

    app = create_app(db_path=str(tmp_path / "e2e_bnem.db"))
    client = TestClient(app)

    res = client.post(
        "/api/analyze-chunk",
        json={
            "audio_b64": _to_wav_b64(mix, sr=sr),
            "sample_rate": sr,
            "user_id": "e2e_bnem_user",
            "latitude": 18.4636,
            "longitude": 73.8682,
            "force_sos": True,
            "ambient_gain_db": 14.0,
            "speech_suppression": 0.90,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["triggered"] is True
    assert data["enhanced_background_wav_b64"] is not None
    assert data["raw_snippet_wav_b64"] is not None

    bg_bytes = base64.b64decode(data["enhanced_background_wav_b64"])
    raw_bytes = base64.b64decode(data["raw_snippet_wav_b64"])
    assert bg_bytes[:4] == b"RIFF"

    bg_wav, bg_sr = sf.read(io.BytesIO(bg_bytes), dtype="float32")
    raw_wav, raw_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    assert bg_sr == 16000 and raw_sr == 16000
    assert len(bg_wav) == len(raw_wav)

    peak_dbfs = 20.0 * np.log10(float(np.max(np.abs(bg_wav))) + 1e-12)
    assert peak_dbfs <= -0.99

    sp_slice = slice(int(0.35 * sr), int(0.95 * sr))
    amb_slice = slice(int(1.40 * sr), int(1.85 * sr))
    asr_in = 20.0 * np.log10(
        (np.sqrt(np.mean(raw_wav[amb_slice] ** 2)) + 1e-12) / (np.sqrt(np.mean(raw_wav[sp_slice] ** 2)) + 1e-12)
    )
    asr_out = 20.0 * np.log10(
        (np.sqrt(np.mean(bg_wav[amb_slice] ** 2)) + 1e-12) / (np.sqrt(np.mean(bg_wav[sp_slice] ** 2)) + 1e-12)
    )
    assert (asr_out - asr_in) >= 5.0


def test_e2e_2_instant_speech_onset_classification_with_gps(tmp_path):
    """
    Test 2 — Instant Speech-Onset Classification (Mid-Meeting Scenario):
      - Streams 2 silent/muted chunks (VAD == False), then 1 spoken chunk in noisy street/transit context.
      - Verifies SPEECH_ONSET fires immediately on chunk 3, logs exact GPS (18.4636, 73.8682),
        and classifies noisy environment accurately without waiting for stop.
    """
    sr = 16000
    rng = np.random.default_rng(42)
    db_path = str(tmp_path / "e2e_speech_onset.db")
    app = create_app(db_path=db_path)
    client = TestClient(app)

    # Chunks 1 & 2: Muted / quiet silence (VAD == False)
    for _ in range(2):
        sil = rng.normal(0.0, 0.0025, size=sr).astype(np.float32)
        r = client.post(
            "/api/analyze-chunk",
            json={
                "audio_b64": _to_wav_b64(sil, sr=sr),
                "sample_rate": sr,
                "user_id": "mid_meeting_user",
                "latitude": 18.4636,
                "longitude": 73.8682,
            },
        )
        assert r.status_code == 200
        assert r.json()["vad_active"] is False

    # Chunk 3: Spoken chunk from a noisy TRANSIT/STREET sample (real manifest clip if present, else synthetic)
    import json, os
    chunk3 = None
    manifest_path = os.path.join("data", "synthetic", "dataset_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        for item in manifest.get("samples", []):
            if item.get("environment") in ("TRANSIT", "STREET"):
                mix_p = os.path.join("data", "synthetic", item["mixture_file"])
                if os.path.exists(mix_p):
                    y_arr, _ = sf.read(mix_p, dtype="float32")
                    y_mono = y_arr[:, 0] if y_arr.ndim > 1 else y_arr
                    # Pick 2.0s slice containing clear voice + noise (0.5s..2.5s)
                    chunk3 = y_mono[int(0.5 * sr):int(2.5 * sr)].astype(np.float32)
                    break

    if chunk3 is None:
        t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False)
        street_bg = (0.07 * rng.normal(0.0, 1.0, size=2 * sr) + 0.05 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
        prosody = 2.0 * np.pi * 210.0 * t - (15.0 / 2.0) * np.cos(2.0 * np.pi * 2.5 * t)
        voice = (0.20 * np.sin(prosody) + 0.14 * np.sin(2.0 * prosody) + 0.08 * np.sin(3.0 * prosody)).astype(np.float32)
        chunk3 = (street_bg + voice).astype(np.float32)

    r3 = client.post(
        "/api/analyze-chunk",
        json={
            "audio_b64": _to_wav_b64(chunk3, sr=sr),
            "sample_rate": sr,
            "user_id": "mid_meeting_user",
            "latitude": 18.4636,
            "longitude": 73.8682,
            "location_accuracy_m": 7.5,
        },
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["vad_active"] is True
    assert d3["triggered"] is True
    assert d3["trigger_type"] == "SPEECH_ONSET"
    assert d3["environment"] in SCENE_CLASSES
    assert d3["environment"] != "QUIET_INDOOR"
    assert d3["ledger_entry_id"] is not None

    ledger = SQLiteAuditLedger(db_path=db_path)
    recs = ledger.get_all_records(user_id="mid_meeting_user")
    assert len(recs) == 1
    assert recs[0]["latitude"] == pytest.approx(18.4636, abs=1e-5)
    assert recs[0]["longitude"] == pytest.approx(73.8682, abs=1e-5)
    assert recs[0]["trigger_type"] == "SPEECH_ONSET"


def test_e2e_3_silent_panic_acoustic_distress_without_speech(tmp_path):
    """
    Test 3 — Silent Panic / Acoustic Distress Detection (User Cannot Speak):
      - Streams 2 quiet baseline chunks, then 1 chunk containing a 0 dBFS impulse/alarm burst with zero speech.
      - Verifies ACOUSTIC_DISTRESS fires with risk_level == 'HIGH', GPS coordinates attached,
        and returns transient enhanced_background_wav_b64 from the circular lookback buffer.
    """
    sr = 16000
    rng = np.random.default_rng(99)
    app = create_app(db_path=str(tmp_path / "e2e_panic.db"))
    client = TestClient(app)

    for _ in range(2):
        quiet = rng.normal(0.0, 0.003, size=sr).astype(np.float32)
        client.post(
            "/api/analyze-chunk",
            json={
                "audio_b64": _to_wav_b64(quiet, sr=sr),
                "sample_rate": sr,
                "user_id": "silent_panic_user",
                "latitude": 18.4575,
                "longitude": 73.8508,
            },
        )

    # Non-speech sudden 0 dBFS transient impulse + alarm burst (VAD == False)
    panic_chunk = rng.normal(0.0, 0.003, size=sr).astype(np.float32)
    panic_chunk[3000:6000] = np.clip(rng.normal(0.0, 0.55, size=3000), -0.99, 0.99).astype(np.float32)
    panic_chunk[3200] = 0.99

    rp = client.post(
        "/api/analyze-chunk",
        json={
            "audio_b64": _to_wav_b64(panic_chunk, sr=sr),
            "sample_rate": sr,
            "user_id": "silent_panic_user",
            "latitude": 18.4575,
            "longitude": 73.8508,
            "location_accuracy_m": 5.0,
        },
    )
    assert rp.status_code == 200
    dp = rp.json()
    assert dp["triggered"] is True
    assert dp["trigger_type"] == "ACOUSTIC_DISTRESS"
    assert dp["risk_level"] == "HIGH"
    assert dp["latitude"] == pytest.approx(18.4575, abs=1e-5)
    assert dp["longitude"] == pytest.approx(73.8508, abs=1e-5)
    assert dp["enhanced_background_wav_b64"] is not None
    assert base64.b64decode(dp["enhanced_background_wav_b64"])[:4] == b"RIFF"


def test_e2e_4_memory_ceiling_zero_voice_and_tamper_detection(tmp_path):
    """
    Test 4 — Memory Ceiling & Zero-Voice Cryptographic Proof:
      - Streams 30 consecutive 1.0s chunks; confirms buffer_kb <= 640 KB (10.0s cap).
      - Queries GET /api/logs/{user_id}, asserts chain_valid == True and ZERO raw audio fields in DB.
      - Calls POST /api/logs/{user_id}/simulate-tamper and asserts chain_valid flips to False.
    """
    sr = 16000
    rng = np.random.default_rng(7)
    db_path = str(tmp_path / "e2e_ceiling_tamper.db")
    app = create_app(db_path=db_path)
    client = TestClient(app)

    quiet_b64 = _to_wav_b64(rng.normal(0.0, 0.004, size=sr).astype(np.float32), sr=sr)

    last_res = None
    for idx in range(30):
        res = client.post(
            "/api/analyze-chunk",
            json={
                "audio_b64": quiet_b64,
                "sample_rate": sr,
                "user_id": "ceiling_user",
                "latitude": 18.4575,
                "longitude": 73.8508,
                "force_sos": (idx == 29),
            },
        )
        assert res.status_code == 200
        last_res = res.json()

    assert last_res is not None
    assert last_res["buffer_kb"] <= 640.0
    assert last_res["buffer_valid_seconds"] == 10.0

    logs_res = client.get("/api/logs/ceiling_user")
    assert logs_res.status_code == 200
    logs_json = logs_res.json()
    assert logs_json["chain_valid"] is True
    assert logs_json["count"] >= 1

    # Confirm Zero-Voice policy: no audio keys or columns exist in SQLite table
    conn = sqlite3.connect(db_path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(forensic_logs)").fetchall()}
    conn.close()
    assert cols.isdisjoint(SQLiteAuditLedger.FORBIDDEN_FIELDS)
    for rec in logs_json["records"]:
        assert set(rec.keys()).isdisjoint(SQLiteAuditLedger.FORBIDDEN_FIELDS)

    # Simulate GPS tampering via backend endpoint and confirm chain_valid flips False
    tamper_res = client.post("/api/logs/ceiling_user/simulate-tamper", json={"field": "latitude"})
    assert tamper_res.status_code == 200
    t_json = tamper_res.json()
    assert t_json["chain_valid"] is False
    assert "HMAC" in t_json["error"]


def test_e2e_5_android_m4a_container_decode(tmp_path):
    """
    Test 5 — Android Expo M4A (AAC / 44.1 kHz stereo) Container Decode:
      - Synthesizes an in-memory .m4a (AAC in MP4/M4A container) mimicking expo-audio HIGH_QUALITY on Android.
      - POSTs base64 payload + filename='recording.m4a' to /api/analyze-chunk.
      - Verifies 200 OK, clean 16 kHz mono decode, and valid BNEM WAV response without 500 error.
    """
    import av

    in_sr = 44100
    duration_s = 1.5
    t = np.linspace(0.0, duration_s, int(in_sr * duration_s), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.25 * np.sin(2.0 * np.pi * 440.0 * t), 0.25 * np.sin(2.0 * np.pi * 440.0 * t)], axis=0)

    bio = io.BytesIO()
    with av.open(bio, mode="w", format="ipod") as container:
        stream = container.add_stream("aac", rate=in_sr)
        stream.layout = "stereo"
        pcm_int16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(pcm_int16, format="s16p", layout="stereo")
        frame.sample_rate = in_sr
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    m4a_bytes = bio.getvalue()
    assert b"ftyp" in m4a_bytes[:16]

    app = create_app(db_path=str(tmp_path / "e2e_m4a.db"))
    client = TestClient(app)
    res = client.post(
        "/api/analyze-chunk",
        json={
            "audio_b64": base64.b64encode(m4a_bytes).decode("ascii"),
            "filename": "recording.m4a",
            "sample_rate": in_sr,
            "user_id": "android_m4a_user",
            "latitude": 18.4575,
            "longitude": 73.8508,
            "force_sos": True,
            "always_enhance_bg": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["triggered"] is True
    assert data["buffer_valid_seconds"] == pytest.approx(duration_s, abs=0.2)
    assert data["enhanced_background_wav_b64"] is not None
    assert base64.b64decode(data["enhanced_background_wav_b64"])[:4] == b"RIFF"
