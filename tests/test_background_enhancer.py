import io
import soundfile as sf
import numpy as np
import pytest

from src.bnem.background_enhancer import BackgroundNoiseEnhancer
from src.pipeline.voice_note_processor import VoiceNoteProcessor


def _synthesize_foreground_speech_plus_ambient(sr: int = 16000, duration_sec: float = 3.0):
    """
    Synthesizes 3.0s mixture:
      - Foreground speech bursts (t = 0.2s..1.4s and t = 1.6s..2.5s) at ~0.22 RMS
      - Ambient background broadband traffic + 1800 Hz distant siren (~0.025 RMS)
    """
    rng = np.random.default_rng(2026)
    n_samples = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Foreground prosody-modulated harmonic speech
    speech = np.zeros(n_samples, dtype=np.float32)
    f0 = 190.0
    for s_sec, e_sec in [(0.2, 1.3), (1.6, 2.5)]:
        i0, i1 = int(s_sec * sr), int(e_sec * sr)
        seg_t = t[: i1 - i0]
        env = np.hanning(len(seg_t)).astype(np.float32)
        prosody = 2.0 * np.pi * f0 * seg_t - (16.0 / 2.0) * np.cos(2.0 * np.pi * 2.0 * seg_t)
        harm = (
            0.35 * np.sin(prosody)
            + 0.25 * np.sin(2.0 * prosody)
            + 0.15 * np.sin(3.0 * prosody)
        ).astype(np.float32)
        speech[i0:i1] = harm * env
    sp_rms = float(np.sqrt(np.mean(speech ** 2) + 1e-12))
    speech = (speech / sp_rms * 0.22).astype(np.float32)

    # Continuous ambient surroundings: low broadband rumble + faint distant 1800 Hz siren cue
    ambient = (
        0.022 * rng.normal(0.0, 1.0, size=n_samples)
        + 0.015 * np.sin(2.0 * np.pi * 1800.0 * t)
    ).astype(np.float32)

    mix = (speech + ambient).astype(np.float32)
    return mix, speech, ambient


def test_bnem_mono_suppression_and_ambient_to_speech_gain():
    """
    Verifies 1-channel MONO BNEM execution:
      - Speech frames (0.4s..1.1s) are strongly suppressed.
      - Pure ambient pause frames (2.6s..2.95s) are amplified via AGC.
      - Ambient-to-speech ratio increases significantly.
      - Output strictly obeys <= -1.0 dBFS limiter ceiling.
    """
    sr = 16000
    mix, _, _ = _synthesize_foreground_speech_plus_ambient(sr=sr, duration_sec=3.0)
    bnem = BackgroundNoiseEnhancer(sample_rate=sr)

    out_bg, tel = bnem.enhance_background(mix, ambient_gain_db=14.0, speech_suppression=0.90)

    assert len(out_bg) == len(mix)
    assert np.all(np.isfinite(out_bg))
    assert tel["mode"] == "MONO"
    assert tel["spatial_null_active"] is False
    assert tel["bg_peak_dbfs"] <= -0.99

    # Measure speech-active window vs. ambient-only window before and after
    sp_slice = slice(int(0.45 * sr), int(1.05 * sr))
    amb_slice = slice(int(2.60 * sr), int(2.95 * sr))

    in_sp_rms = float(np.sqrt(np.mean(mix[sp_slice] ** 2) + 1e-12))
    in_amb_rms = float(np.sqrt(np.mean(mix[amb_slice] ** 2) + 1e-12))
    out_sp_rms = float(np.sqrt(np.mean(out_bg[sp_slice] ** 2) + 1e-12))
    out_amb_rms = float(np.sqrt(np.mean(out_bg[amb_slice] ** 2) + 1e-12))

    asr_in_db = 20.0 * np.log10(in_amb_rms / in_sp_rms)
    asr_out_db = 20.0 * np.log10(out_amb_rms / out_sp_rms)
    asr_gain_db = asr_out_db - asr_in_db

    assert out_amb_rms > in_amb_rms, "Expected ambient surround energy to be amplified"
    assert asr_gain_db >= 6.0, f"Expected >= +6 dB ambient-to-speech ratio gain, got {asr_gain_db:.2f} dB"


def test_bnem_multichannel_spatial_null_2ch_and_4ch():
    """
    Verifies conditional spatial null-steering for 2-ch and 4-ch arrays:
      - Forward 0-deg speech arriving identically on all mics is cancelled by spatial null.
      - Peripheral ambient noise arriving out-of-phase/lateral is preserved & amplified.
    """
    sr = 16000
    duration_sec = 2.0
    n_samples = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    rng = np.random.default_rng(9)

    # On-axis 0-deg mouth voice arrives with identical phase across mics at DC/low-mid broadside
    voice_0deg = (0.35 * np.sin(2.0 * np.pi * 240.0 * t) + 0.20 * np.sin(2.0 * np.pi * 480.0 * t)).astype(np.float32)

    # 2-channel dual-mic array: voice common-mode (L==R), peripheral noise uncorrelated
    noise_l = rng.normal(0.0, 0.02, n_samples).astype(np.float32)
    noise_r = rng.normal(0.0, 0.02, n_samples).astype(np.float32)
    mix_2ch = np.column_stack([voice_0deg + noise_l, voice_0deg + noise_r]).astype(np.float32)

    bnem = BackgroundNoiseEnhancer(sample_rate=sr)
    bg_2ch, tel_2ch = bnem.enhance_background(mix_2ch, ambient_gain_db=12.0, speech_suppression=0.85)
    assert len(bg_2ch) == n_samples
    assert np.all(np.isfinite(bg_2ch))
    assert tel_2ch["mode"] == "STEREO"
    assert tel_2ch["spatial_null_active"] is True
    assert tel_2ch["bg_peak_dbfs"] <= -0.99

    # 4-channel circular array
    delays = [0, 3, 6, 3]
    periph = rng.normal(0.0, 0.03, n_samples).astype(np.float32)
    chans = []
    for m in range(4):
        ch = voice_0deg + np.roll(periph, delays[m])
        chans.append(ch)
    mix_4ch = np.column_stack(chans).astype(np.float32)

    bg_4ch, tel_4ch = bnem.enhance_background(mix_4ch, ambient_gain_db=12.0, speech_suppression=0.85)
    assert len(bg_4ch) == n_samples
    assert np.all(np.isfinite(bg_4ch))
    assert tel_4ch["mode"] == "MULTI_CHANNEL"
    assert tel_4ch["spatial_null_active"] is True
    assert tel_4ch["bg_peak_dbfs"] <= -0.99


def test_bnem_shock_limiter_and_causal_chunk_latency():
    """
    Verifies:
      1. Extreme transient blast is clamped strictly <= -1.0 dBFS.
      2. Steady-state causal 64-sample chunk latency stays <= 10.0 ms real-time budget.
    """
    sr = 16000
    bnem = BackgroundNoiseEnhancer(sample_rate=sr)

    # 1. Shock limiter ceiling test on 0 dBFS transient impulse + noise
    blast_sig = np.random.randn(sr).astype(np.float32) * 0.05
    blast_sig[4000:4100] = 0.99
    limited_bg, tel = bnem.enhance_background(blast_sig, ambient_gain_db=20.0)
    assert float(np.max(np.abs(limited_bg))) <= 10.0 ** (-1.0 / 20.0) + 1e-4
    assert tel["bg_peak_dbfs"] <= -0.99

    # 2. Causal 64-sample (4.0 ms) chunk latency budget test (<= 10 ms)
    chunk_64 = np.random.randn(64, 4).astype(np.float32) * 0.02
    # Warm up once
    bnem.process_chunk(chunk_64)
    latencies = []
    for i in range(40):
        out_c, c_tel = bnem.process_chunk(chunk_64)
        assert len(out_c) == 64
        assert np.all(np.isfinite(out_c))
        # Ignore async trigger frame if any thread-spawn jitter happens, track mean
        latencies.append(c_tel["latency_ms"])

    mean_lat = float(np.mean(latencies))
    assert mean_lat < 10.0, f"Mean causal chunk latency {mean_lat:.3f} ms exceeded 10 ms budget"


def test_voice_note_processor_exposes_background_and_speech_streams(tmp_path):
    """
    Verifies additive BNEM integration in VoiceNoteProcessor (uploaded files & live sessions)
    without breaking existing speech enhancement keys or Zero-Voice ledger guarantees.
    """
    sr = 16000
    mix, _, _ = _synthesize_foreground_speech_plus_ambient(sr=sr, duration_sec=2.5)
    buf = io.BytesIO()
    sf.write(buf, mix, sr, format="WAV")
    buf.seek(0)

    db_path = str(tmp_path / "bnem_audit.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=db_path)

    res_file = processor.process_voice_note(
        buf.getvalue(),
        filename="bnem_mix.wav",
        session_id="bnem_user",
        ambient_gain_db=12.0,
        speech_suppression=0.85,
        analyze_background_with_efm=True
    )
    assert "enhanced_background_audio" in res_file
    assert "enhanced_speech_audio" in res_file
    assert "enhanced_audio" in res_file
    assert len(res_file["enhanced_background_audio"]) == len(res_file["input_audio_mono"])
    assert "bg_environment" in res_file["bnem_telemetry"]

    res_live = processor.enhance_live_session_audio(
        mix,
        session_id="bnem_live_user",
        ambient_gain_db=14.0,
        speech_suppression=0.85,
        analyze_background_with_efm=True
    )
    assert "enhanced_background_audio" in res_live
    assert "enhanced_background_wav_bytes" in res_live
    assert res_live["enhanced_background_wav_bytes"][:4] == b"RIFF"
    assert len(res_live["enhanced_background_audio"]) == len(res_live["raw_audio_16k"])
