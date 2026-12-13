import io
import numpy as np
import pytest
import soundfile as sf
import torch

from src.pipeline.voice_note_processor import VoiceNoteProcessor, RollingAudioStreamBuffer
from src.pipeline.audio_router import DynamicAudioRouter
from src.aam.pipeline import AdaptiveAudioEnhancer


def _generate_quiet_room_speech_clip(sr: int = 16000, duration_sec: float = 6.0, noise_dbfs: float = -45.0) -> np.ndarray:
    """Generates clean natural-cadence speech mixed with low-level -45 dBFS room hiss."""
    rng = np.random.default_rng(42)
    n_samples = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Low-level -45 dBFS stationary room hiss
    noise_rms = 10.0 ** (noise_dbfs / 20.0)
    room_hiss = rng.normal(0.0, noise_rms, size=n_samples).astype(np.float32)

    # Normal speech bursts with prosody modulation and wideband consonant fricative energy
    speech = np.zeros(n_samples, dtype=np.float32)
    f0 = 185.0
    for start_sec in [0.5, 2.0, 3.8, 5.0]:
        s_idx = int(start_sec * sr)
        e_idx = min(n_samples, int((start_sec + 0.85) * sr))
        seg_t = t[: e_idx - s_idx]
        env = np.hanning(len(seg_t)).astype(np.float32)
        prosody = 2.0 * np.pi * f0 * seg_t - (15.0 / 2.0) * np.cos(2.0 * np.pi * 2.0 * seg_t)
        consonant_noise = rng.normal(0.0, 0.015, size=len(seg_t)).astype(np.float32)
        sig = (
            0.10 * np.sin(prosody)
            + 0.06 * np.sin(2.0 * prosody)
            + 0.04 * np.sin(3.0 * prosody)
            + consonant_noise
        ).astype(np.float32)
        speech[s_idx:e_idx] = sig * env

    return (speech + room_hiss).astype(np.float32)


def test_quiet_room_with_speech_consistent_across_5_windows(tmp_path):
    """
    Scenario 1: Low-level -45 dBFS room hiss mixed with normal speech.
      - Asserts raw pre-normalized bg_dbfs < -36.0 triggers quiet gate cleanly.
      - Asserts RollingAudioStreamBuffer predicts QUIET_INDOOR across 5 consecutive rolling windows.
      - Asserts speech RMS is preserved and Path B active mono enhancement applies +2.5 dB consonant EQ.
    """
    sr = 16000
    clip = _generate_quiet_room_speech_clip(sr=sr, duration_sec=6.0, noise_dbfs=-45.0)

    db_path = str(tmp_path / "quiet_speech.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_path)

    # Check RollingAudioStreamBuffer across 5 consecutive 1.0s hops (2.0s sliding windows)
    rolling = RollingAudioStreamBuffer(sample_rate=sr, window_sec=2.0)
    predicted_envs = []
    # Prime first 1.0s, then stream 5 consecutive 1.0s hops and evaluate each
    rolling.ingest_frame(clip[:sr], native_sr=sr)
    for hop_idx in range(1, 6):
        start = hop_idx * sr
        end = min(len(clip), (hop_idx + 1) * sr)
        rolling.ingest_frame(clip[start:end], native_sr=sr)
        telemetry = rolling.evaluate_live_window(processor)
        assert telemetry is not None
        predicted_envs.append(telemetry["environment"])
        assert telemetry["bg_dbfs"] < -36.0
        assert 90.0 <= telemetry["confidence"] <= 96.5

    assert predicted_envs == ["QUIET_INDOOR"] * 5, f"Expected 5x QUIET_INDOOR, got {predicted_envs}"

    # Verify full VoiceNoteProcessor execution & speech preservation
    buf = io.BytesIO()
    sf.write(buf, clip, sr, format="WAV")
    buf.seek(0)
    result = processor.process_voice_note(buf.getvalue(), filename="quiet_speech.wav", session_id="test_quiet_speech")

    assert result["environment"] == "QUIET_INDOOR"
    assert 0.90 <= result["confidence"] <= 0.96
    assert result["consonant_boost_db"] == pytest.approx(2.5, abs=0.1)

    in_speech_rms = float(np.sqrt(np.mean(result["input_audio_mono"][int(0.6 * sr):int(1.2 * sr)] ** 2)))
    out_speech_rms = float(np.sqrt(np.mean(result["enhanced_audio"][int(0.6 * sr):int(1.2 * sr)] ** 2)))
    assert np.all(np.isfinite(result["enhanced_audio"]))
    assert out_speech_rms >= 0.70 * in_speech_rms

    # Also verify AdaptiveAudioEnhancer MONO route stays active (no MVDR crash, mask floor alpha=0.15, +2.5 dB EQ)
    enhancer = AdaptiveAudioEnhancer(sample_rate=sr)
    enh_mono, aam_telemetry = enhancer.enhance(clip[:2 * sr], ambient_spl_dba=40.0, apply_dccrn=True)
    assert aam_telemetry["mode"] == "MONO"
    assert aam_telemetry["stage1_bypass_beamformer"] is True
    assert aam_telemetry["stage4_consonant_boost_db"] == pytest.approx(2.5, abs=0.05)
    assert np.all(np.isfinite(enh_mono))


def test_pure_silence_and_faint_laptop_hum_no_peak_normalization(tmp_path):
    """
    Scenario 2: -50 dBFS noise floor (pure silence / faint laptop hum).
      - Asserts peak normalization is NOT applied (max(abs(output)) < 0.05).
      - Asserts classification is QUIET_INDOOR with confidence 0.90-0.96.
      - Asserts live rolling raw_amplitude stays flat and < 0.05 (no creeping graph).
    """
    sr = 16000
    rng = np.random.default_rng(7)
    n_samples = int(5.0 * sr)
    t = np.linspace(0.0, 5.0, n_samples, endpoint=False)

    # -50 dBFS faint laptop hum + mic floor (peak ~ 0.015 << 0.08)
    noise_rms = 10.0 ** (-50.0 / 20.0)  # ~0.00316
    hum = 0.002 * np.sin(2.0 * np.pi * 60.0 * t).astype(np.float32)
    hiss = rng.normal(0.0, noise_rms, size=n_samples).astype(np.float32)
    faint_signal = (hum + hiss).astype(np.float32)

    raw_metrics = DynamicAudioRouter.compute_raw_energy_metrics(faint_signal, sample_rate=sr)
    assert raw_metrics["raw_peak"] < 0.05
    assert raw_metrics["bg_dbfs"] < -36.0

    db_path = str(tmp_path / "faint_hum.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_path)

    buf = io.BytesIO()
    sf.write(buf, faint_signal, sr, format="WAV")
    buf.seek(0)

    loaded = processor.load_audio(buf.getvalue())
    assert float(np.max(np.abs(loaded))) < 0.05

    result = processor.process_voice_note(buf.getvalue(), filename="faint_hum.wav", session_id="test_faint_hum")
    assert result["environment"] == "QUIET_INDOOR"
    assert 0.90 <= result["confidence"] <= 0.96
    assert float(np.max(np.abs(result["input_audio_mono"]))) < 0.05
    assert float(np.max(np.abs(result["enhanced_audio"]))) < 0.05

    # Rolling stream stability check: raw_amplitude must stay low across 4s (no creep)
    rolling = RollingAudioStreamBuffer(sample_rate=sr, window_sec=2.0)
    raw_amps = []
    for sec in range(4):
        rolling.ingest_frame(faint_signal[sec * sr:(sec + 1) * sr], native_sr=sr)
        entry = rolling.evaluate_live_window(processor)
        if entry is not None:
            raw_amps.append(entry["raw_amplitude"])
            assert entry["environment"] == "QUIET_INDOOR"
    assert all(a < 0.05 for a in raw_amps)


def test_loud_street_transit_noise_bypasses_quiet_gate(tmp_path):
    """
    Scenario 3: -15 dBFS heavy street/transit engine & broadband noise mixture.
      - Asserts quiet gate does NOT trigger (bg_dbfs >= -36.0).
      - Asserts DWS-CNN runs normally and classifies outside QUIET_INDOOR.
    """
    sr = 16000
    rng = np.random.default_rng(99)
    n_samples = int(4.0 * sr)
    t = np.linspace(0.0, 4.0, n_samples, endpoint=False)

    # Dense -15 dBFS broadband street rumble + low-mid engine + traffic noise
    target_rms = 10.0 ** (-15.0 / 20.0)  # ~0.1778
    rumble = (
        0.55 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.45 * rng.normal(0.0, 1.0, size=n_samples)
    ).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(rumble ** 2) + 1e-12))
    loud_mix = (rumble / cur_rms * target_rms).astype(np.float32)

    raw_metrics = DynamicAudioRouter.compute_raw_energy_metrics(loud_mix, sample_rate=sr)
    assert raw_metrics["bg_dbfs"] >= -36.0, f"Expected loud bg_dbfs >= -36, got {raw_metrics['bg_dbfs']}"

    db_path = str(tmp_path / "loud_noise.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_path)

    buf = io.BytesIO()
    sf.write(buf, loud_mix, sr, format="WAV")
    buf.seek(0)
    result = processor.process_voice_note(buf.getvalue(), filename="loud_street.wav", session_id="test_loud")

    assert result["environment"] != "QUIET_INDOOR", f"Quiet gate falsely triggered on -15 dBFS noise: {result['environment']}"
    assert result["environment"] in ["STREET", "TRANSIT", "CAFE_PUBLIC", "OFFICE"]
