import os
import io
import threading
import pytest
import numpy as np
import soundfile as sf

from src.pipeline.audio_router import DynamicAudioRouter
from src.pipeline.voice_note_processor import VoiceNoteProcessor
from src.efm.ledger import SQLiteAuditLedger, GENESIS_HASH
from src.evaluation.verify_ledger import AuditLedgerVerifier


def test_mono_audio_routing():
    """
    Directive 1 Verification:
    Tests that 1-channel mono inputs (1D array, (N, 1) or (1, N))
    correctly bypass MVDR spatial beamforming and route directly as mono.
    """
    router = DynamicAudioRouter()
    sr = 16000
    n_samples = sr * 2

    # 1. 1D mono array
    sig_1d = np.sin(np.linspace(0, 10, n_samples)).astype(np.float32)
    res_1d = router.ingest(sig_1d)
    assert res_1d["mode"] == "MONO"
    assert res_1d["beamform"] is False
    assert res_1d["audio_mono"].ndim == 1
    assert len(res_1d["audio_mono"]) == n_samples
    assert res_1d["audio_multichannel"] is None

    # 2. 2D array with shape (samples, 1)
    sig_2d_col = sig_1d[:, np.newaxis]
    res_col = router.ingest(sig_2d_col)
    assert res_col["mode"] == "MONO"
    assert res_col["beamform"] is False
    assert res_col["audio_mono"].ndim == 1
    assert len(res_col["audio_mono"]) == n_samples
    assert res_col["audio_multichannel"] is None

    # 3. 2D array with shape (1, samples)
    sig_2d_row = sig_1d[np.newaxis, :]
    res_row = router.ingest(sig_2d_row)
    assert res_row["mode"] == "MONO"
    assert res_row["beamform"] is False
    assert res_row["audio_mono"].ndim == 1
    assert len(res_row["audio_mono"]) == n_samples


def test_multichannel_audio_routing():
    """
    Directive 1 Verification:
    Tests that multi-channel inputs (stereo 2-ch or 4-ch array)
    activate spatial beamforming.
    """
    router = DynamicAudioRouter()
    sr = 16000
    n_samples = sr * 2

    # 1. Stereo (dual-mic earpods: 2 channels)
    sig_stereo = np.random.randn(n_samples, 2).astype(np.float32)
    res_stereo = router.ingest(sig_stereo)
    assert res_stereo["mode"] == "STEREO"
    assert res_stereo["beamform"] is True
    assert res_stereo["audio_mono"].ndim == 1
    assert res_stereo["audio_multichannel"].shape == (n_samples, 2)

    # 2. 4-Channel circular array (ReSpeaker: 4 channels)
    sig_4ch = np.random.randn(n_samples, 4).astype(np.float32)
    res_4ch = router.ingest(sig_4ch)
    assert res_4ch["mode"] == "MULTI_CHANNEL"
    assert res_4ch["beamform"] is True
    assert res_4ch["audio_mono"].ndim == 1
    assert res_4ch["audio_multichannel"].shape == (n_samples, 4)


def test_concurrent_sqlite_audit_ledger(tmp_path):
    """
    Directive 3 & 4 Verification:
    Simulates 3 concurrent users (User_Alpha, User_Beta, User_Gamma)
    writing forensic records simultaneously to the SQLite audit ledger in WAL mode.
    Asserts:
      - 30 records successfully written without deadlocks or locking errors.
      - Per-user hash chains remain strictly valid and continuous.
      - HMAC signatures verify 100% across all concurrent entries.
    """
    db_file = str(tmp_path / "concurrent_audit.db")
    key_file = "secret_key.bin"

    ledger = SQLiteAuditLedger(db_path=db_file, key_path=key_file)
    users = ["User_Alpha", "User_Beta", "User_Gamma"]
    records_per_user = 10
    errors = []

    def worker_thread(user_id: str):
        try:
            for i in range(records_per_user):
                ledger.create_record(
                    user_id=user_id,
                    environment="OFFICE" if i % 2 == 0 else "STREET",
                    confidence=0.85 + (i * 0.01),
                    ambient_spl_db=55.0 + i,
                    snr_db=12.0 + (i * 0.5),
                    status_flag="CONCURRENT_TEST_ACTIVE"
                )
        except Exception as e:
            errors.append(f"Thread for {user_id} failed: {str(e)}")

    threads = [threading.Thread(target=worker_thread, args=(uid,)) for uid in users]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Assert no thread crashed or timed out on DB locks
    assert len(errors) == 0, f"Concurrent write errors encountered: {errors}"

    # Verify counts
    total_records = ledger.count_records()
    assert total_records == len(users) * records_per_user, f"Expected 30 records, got {total_records}"

    for uid in users:
        u_count = ledger.count_records(user_id=uid)
        assert u_count == records_per_user, f"User {uid} expected {records_per_user} records, got {u_count}"

    # Cryptographic hash chain verification across all users
    valid, err_msg = ledger.verify_chain()
    assert valid is True, f"SQLite hash chain corrupted under concurrency: {err_msg}"

    # Verifier tool integration test
    verifier = AuditLedgerVerifier(key_path=key_file)
    verif_res = verifier.verify_file(db_file)
    assert verif_res["valid"] is True
    assert verif_res["total_records"] == 30


def test_rolling_inference_pipeline_and_sqlite_output(tmp_path):
    """
    Directive 2 Verification:
    Tests rolling sliding-window inference (2.0s window, 1.0s hop) on arbitrary-length
    audio and ensures forensic records are written into SQLite ledger with WAL mode.
    """
    db_file = str(tmp_path / "voice_note_audit.db")
    sr = 16000
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_file)

    # 3.5 seconds of synthetic audio (will generate multiple sliding windows)
    t = np.linspace(0, 3.5, int(3.5 * sr), endpoint=False)
    sig = (0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV")
    buf.seek(0)

    result = processor.process_voice_note(
        buf,
        filename="test_rolling.wav",
        session_id="user_live_tester"
    )

    # 1. Assert rolling timeline is generated
    assert "telemetry" in result
    assert "rolling_timeline" in result["telemetry"]
    timeline = result["telemetry"]["rolling_timeline"]
    assert len(timeline) >= 2, f"Expected at least 2 sliding windows for 3.5s audio, got {len(timeline)}"

    # 2. Check timeline window properties
    for win in timeline:
        assert "start_seconds" in win
        assert "end_seconds" in win
        assert "environment" in win
        assert "confidence" in win
        assert 0.0 <= win["confidence"] <= 1.0

    # 3. Assert SQLite database recorded the entry
    assert os.path.exists(db_file)
    ledger = SQLiteAuditLedger(db_path=db_file)
    records = ledger.get_all_records(user_id="user_live_tester")
    assert len(records) == 1
    assert records[0]["user_id"] == "user_live_tester"
    assert records[0]["status_flag"] == "VOICE_NOTE_ENHANCED"
    assert records[0]["previous_hash"] == GENESIS_HASH
    assert len(records[0]["hmac_signature"]) == 64

    # 4. Verify chain integrity
    valid, err = ledger.verify_chain(user_id="user_live_tester")
    assert valid is True

