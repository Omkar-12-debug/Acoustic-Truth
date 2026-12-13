import os
import io
import pytest
import numpy as np
import soundfile as sf

from src.pipeline.voice_note_processor import VoiceNoteProcessor, process_custom_voice_note
from src.efm.model import SCENE_CLASSES
from src.evaluation.verify_ledger import AuditLedgerVerifier


@pytest.fixture
def sample_mono_wav_bytes():
    """Generates 2.0 seconds of synthetic 16 kHz mono speech-like signal."""
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    # Fundamental + harmonic + consonant band frequencies
    sig = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 880 * t) + 0.2 * np.sin(2 * np.pi * 2800 * t)
    sig = sig.astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV")
    buf.seek(0)
    return buf.getvalue()


def test_voice_note_audio_conversion_and_spatialization(sample_mono_wav_bytes):
    """
    Test 1: Verifies audio ingestion, resampling, normalization,
    and 4-channel spatial array simulation.
    """
    processor = VoiceNoteProcessor(sample_rate=16000)

    # 1. Audio load
    audio = processor.load_audio(sample_mono_wav_bytes)
    assert isinstance(audio, np.ndarray)
    assert audio.ndim == 1
    assert len(audio) == 32000
    assert np.all(np.isfinite(audio))
    assert np.max(np.abs(audio)) <= 1.0

    # 2. 4-channel spatial array simulation
    spatial_4ch = processor.simulate_4ch_spatial_array(audio)
    assert spatial_4ch.shape == (32000, 4)
    assert np.all(np.isfinite(spatial_4ch))


def test_voice_note_dual_path_execution(sample_mono_wav_bytes, tmp_path):
    """
    Test 2: Verifies Path A (forensic classification), Path B (enhancement),
    and cryptographic audit ledger generation.
    """
    test_ledger = str(tmp_path / "voice_note_audit.json")
    processor = VoiceNoteProcessor(sample_rate=16000, ledger_path=test_ledger)

    result = processor.process_voice_note(
        sample_mono_wav_bytes,
        filename="test_clip.wav",
        session_id="session_test_vn"
    )

    # Path A validations
    assert result["environment"] in SCENE_CLASSES
    assert 0.0 <= result["confidence"] <= 1.0
    assert "class_probabilities" in result
    assert len(result["class_probabilities"]) == len(SCENE_CLASSES)
    assert result["ambient_spl_db"] >= 30.0
    assert 0.0 <= result["vocal_activity_ratio"] <= 1.0

    # Path B validations
    assert isinstance(result["enhanced_audio"], np.ndarray)
    assert len(result["enhanced_audio"]) == len(result["input_audio_mono"])
    assert result["peak_dbfs"] <= -0.99
    assert result["consonant_boost_db"] > 0.0

    # Audit ledger validations
    assert os.path.exists(test_ledger)
    assert "hmac_signature" in result
    assert len(result["hmac_signature"]) == 64  # SHA-256 hex string

    # Ensure Zero-Voice policy: no raw audio in audit record
    for forbidden in ["audio", "waveform", "samples", "spectrogram"]:
        assert forbidden not in result["audit_record"]

    # Verify ledger integrity
    verifier = AuditLedgerVerifier(key_path="secret_key.bin")
    verif = verifier.verify_file(test_ledger)
    assert verif["valid"] is True
    assert verif["verified_records"] == 1


def test_process_custom_voice_note_functional_wrapper(sample_mono_wav_bytes, tmp_path):
    """
    Test 3: Verifies functional convenience wrapper process_custom_voice_note.
    """
    test_ledger = str(tmp_path / "test_func_ledger.json")
    result = process_custom_voice_note(
        sample_mono_wav_bytes,
        filename="custom_vn.wav",
        ledger_path=test_ledger
    )

    assert result["filename"] == "custom_vn.wav"
    assert result["duration_seconds"] == 2.0
    assert result["environment"] in SCENE_CLASSES
    assert len(result["enhanced_audio"]) > 0
