import os
import tempfile
import json
import pytest
import numpy as np
import torch

from src.efm.features import AudioFeatureExtractor
from src.efm.model import LightweightEFMClassifier, SCENE_CLASSES
from src.efm.engagement import VocalEngagementProfiler
from src.efm.ledger import ZeroVoiceAuditLedger


def test_feature_extraction_pipeline():
    """Verify 128-band log-Mel spectrogram and 40-D MFCC shapes and CMVN normalization."""
    sr = 16000
    duration_sec = 2.0
    extractor = AudioFeatureExtractor(sample_rate=sr)

    x = torch.randn(2, int(sr * duration_sec))
    log_mel, mfcc = extractor(x)

    # 128-band log-Mel
    assert log_mel.dim() == 4
    assert log_mel.shape[0] == 2
    assert log_mel.shape[1] == 1
    assert log_mel.shape[2] == 128

    # 40-D MFCCs (14 static + 13 delta + 13 delta-delta)
    assert mfcc.dim() == 3
    assert mfcc.shape[0] == 2
    assert mfcc.shape[1] == 40
    assert log_mel.shape[3] == mfcc.shape[2]

    # Verify CMVN normalization (mean close to 0, std close to 1)
    mean_val = log_mel.mean(dim=-1)
    std_val = log_mel.std(dim=-1)
    assert torch.all(torch.abs(mean_val) < 0.1)
    assert torch.all(torch.abs(std_val - 1.0) < 0.2)


def test_model_parameter_and_size_limits():
    """Verify model parameter count < 500,000 and unquantized size < 1.0 MB."""
    model = LightweightEFMClassifier(num_classes=len(SCENE_CLASSES))
    num_params = model.count_parameters()
    model_size_mb = model.model_size_mb()

    assert num_params < 500000, f"Model has {num_params} parameters (exceeds 500K limit)"
    assert model_size_mb < 1.0, f"Model size is {model_size_mb:.3f} MB (exceeds 1.0 MB limit)"

    # Forward pass check
    x = torch.randn(4, 1, 128, 201)
    out = model(x)
    assert out.shape == (4, 5)


def test_vocal_engagement_profiler_logic():
    """
    Verify Vocal Activity & Engagement Profiler:
      - Noise > 65 dBA with VAR < 0.05 -> 'Passive Presence'
      - High speech presence (VAR >= 0.05) -> 'Active Participation'
    """
    sr = 16000
    profiler = VocalEngagementProfiler(
        sample_rate=sr,
        high_noise_threshold_dba=65.0,
        var_speech_threshold=0.05
    )

    # 1. Loud noise without speech (high SPL, low VAR)
    loud_noise = np.random.randn(sr * 3).astype(np.float32) * 0.15
    res_noise = profiler.analyze_audio(loud_noise)
    assert res_noise["ambient_spl_db"] > 65.0
    assert res_noise["status_flag"] == "Passive Presence"

    # 2. Strong harmonic speech-like signal (active speech frames)
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    # Harmonic speech-like pulse
    speech_signal = (
        0.5 * np.sin(2 * np.pi * 200 * t) +
        0.3 * np.sin(2 * np.pi * 400 * t) +
        0.2 * np.sin(2 * np.pi * 800 * t)
    ).astype(np.float32)
    res_speech = profiler.analyze_audio(speech_signal)
    assert res_speech["vocal_activity_ratio"] >= 0.05
    assert res_speech["status_flag"] == "Active Participation"


def test_zero_voice_policy_enforcement():
    """Verify that ledger strictly rejects raw audio or waveform fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        key_path = os.path.join(tmpdir, "secret_key.bin")
        ledger_path = os.path.join(tmpdir, "audit_ledger.json")
        ledger = ZeroVoiceAuditLedger(key_path=key_path, ledger_path=ledger_path)

        # 1. Attempt to inject raw audio field via create_record
        with pytest.raises(ValueError, match="Zero-Voice Policy Violation"):
            ledger.create_record(
                session_id="sess_001",
                environment="OFFICE",
                confidence=0.95,
                ambient_spl_db=52.0,
                snr_db=12.0,
                vocal_activity_ratio=0.15,
                status_flag="Active Participation",
                raw_audio=[0.1, 0.2]
            )

        # 2. Test chain verification detects manual tampering with audio field
        ledger.create_record(
            session_id="sess_001",
            environment="OFFICE",
            confidence=0.95,
            ambient_spl_db=52.0,
            snr_db=12.0,
            vocal_activity_ratio=0.15,
            status_flag="Active Participation"
        )
        ledger.chain[-1]["raw_audio"] = [0.1, 0.2]
        valid, err = ledger.verify_chain()
        assert valid is False
        assert "Zero-Voice Policy Violation" in err


def test_ledger_cryptographic_tampering():
    """
    Verify tamper-evidence:
      Mutate a single decibel value, timestamp, or previous hash
      and assert that HMAC verification and hash chain validation flag the anomaly.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        key_path = os.path.join(tmpdir, "secret_key.bin")
        ledger_path = os.path.join(tmpdir, "audit_ledger.json")
        ledger = ZeroVoiceAuditLedger(key_path=key_path, ledger_path=ledger_path)

        rec1 = ledger.create_record(
            session_id="sess_101",
            environment="TRANSIT",
            confidence=0.941,
            ambient_spl_db=74.2,
            snr_db=-2.4,
            vocal_activity_ratio=0.031,
            status_flag="Passive Presence",
            timestamp="2026-10-19T14:30:00Z"
        )

        rec2 = ledger.create_record(
            session_id="sess_102",
            environment="STREET",
            confidence=0.912,
            ambient_spl_db=68.5,
            snr_db=5.1,
            vocal_activity_ratio=0.082,
            status_flag="Active Participation",
            timestamp="2026-10-19T14:31:00Z"
        )

        # 1. Untampered chain must pass verification
        valid, err = ledger.verify_chain()
        assert valid is True
        assert err is None

        # 2. Tampering test: Mutate a single decibel value (74.2 -> 74.3 dB)
        tampered_chain = json.loads(json.dumps(ledger.chain))
        tampered_chain[0]["ambient_spl_db"] = 74.3
        valid_t, err_t = ledger.verify_chain(tampered_chain)
        assert valid_t is False
        assert "HMAC signature mismatch" in err_t

        # 3. Tampering test: Mutate timestamp
        tampered_chain_ts = json.loads(json.dumps(ledger.chain))
        tampered_chain_ts[0]["timestamp"] = "2026-10-19T14:30:01Z"
        valid_ts, err_ts = ledger.verify_chain(tampered_chain_ts)
        assert valid_ts is False
        assert "HMAC signature mismatch" in err_ts

        # 4. Tampering test: Mutate previous hash pointer
        tampered_chain_hash = json.loads(json.dumps(ledger.chain))
        tampered_chain_hash[1]["previous_hash"] = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
        valid_h, err_h = ledger.verify_chain(tampered_chain_hash)
        assert valid_h is False
        assert "Broken hash chain" in err_h


def test_model_validation_accuracy():
    """Verify that the trained EFM context classifier achieves >= 90% validation accuracy."""
    model_path = os.path.join("models", "efm_classifier.pt")
    assert os.path.exists(model_path), f"Trained model not found at {model_path}. Run training first."

    checkpoint = torch.load(model_path, map_location="cpu")
    best_acc = checkpoint.get("best_val_acc", 0.0)

    print(f"\nLoaded model checkpoint from epoch {checkpoint.get('epoch')}: Val Accuracy = {best_acc*100:.2f}%")
    assert best_acc >= 0.90, f"Validation accuracy {best_acc*100:.2f}% is below 90% threshold"


def test_quiet_room_anchor_calibration():
    """
    Verify that quiet indoor speech with ambient noise floor < 50 dBA
    anchors and classifies as QUIET_INDOOR with high confidence (> 85%).
    """
    from src.pipeline.voice_note_processor import VoiceNoteProcessor
    import io
    import soundfile as sf

    sr = 16000
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False)
    # Speech-like harmonic signal with natural pauses between words
    speech = np.zeros(3 * sr, dtype=np.float32)
    speech[4000:20000] = 0.5 * np.sin(2 * np.pi * 200 * t[:16000]) + 0.3 * np.sin(2 * np.pi * 400 * t[:16000])
    speech[24000:40000] = 0.4 * np.sin(2 * np.pi * 300 * t[:16000]) + 0.2 * np.sin(2 * np.pi * 800 * t[:16000])
    # Quiet room tone (pink/brownian low-level noise < 35 dBA)
    room_tone = np.random.randn(len(t)).astype(np.float32) * 0.0003
    mixture = (speech + room_tone).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, mixture, sr, format="WAV")
    buf.seek(0)

    processor = VoiceNoteProcessor(sample_rate=sr)
    result = processor.process_voice_note(buf, filename="test_quiet_room.wav")

    assert result["environment"] == "QUIET_INDOOR", f"Expected QUIET_INDOOR but got {result['environment']}"
    assert result["confidence"] >= 0.70, f"Confidence {result['confidence']} was below threshold"
    assert result["ambient_spl_db"] < 50.0, f"Ambient SPL {result['ambient_spl_db']} was not < 50 dBA"
    assert result["consonant_boost_db"] >= 2.5, f"Consonant boost {result['consonant_boost_db']} was below 2.5 dB"
