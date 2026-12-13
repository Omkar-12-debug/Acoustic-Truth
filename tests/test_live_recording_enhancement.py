import glob
import io
import os
import sqlite3
import numpy as np
import soundfile as sf

from src.efm.model import SCENE_CLASSES
from src.pipeline.voice_note_processor import VoiceNoteProcessor, RollingAudioStreamBuffer


def _synthesize_6s_stream_with_speech_noise_and_tone(sr: int = 16000):
    """Generates 6.0s of 16 kHz audio: modulated speech + broadband noise + 1000 Hz interference tone."""
    rng = np.random.default_rng(123)
    duration_sec = 6.0
    n_samples = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Prosody-modulated multi-harmonic speech
    f0 = 195.0
    prosody = 2.0 * np.pi * f0 * t - (18.0 / 1.5) * np.cos(2.0 * np.pi * 1.5 * t)
    speech_harm = (
        0.35 * np.sin(prosody)
        + 0.25 * np.sin(2.0 * prosody)
        + 0.18 * np.sin(3.0 * prosody)
        + 0.10 * np.sin(2.0 * np.pi * 2900.0 * t)
    )
    envelope = (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)) ** 2
    speech = (speech_harm * envelope).astype(np.float32)
    speech = speech / (np.sqrt(np.mean(speech ** 2)) + 1e-8) * 0.18

    # Background broadband noise (~ -32 dBFS) + persistent 1000 Hz alert beep
    bg_noise = rng.normal(0.0, 0.025, size=n_samples).astype(np.float32)
    tone_1k = (0.20 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)

    mix = (speech + bg_noise + tone_1k).astype(np.float32)
    return mix, speech, tone_1k


def _band_power(sig: np.ndarray, sr: int, freq_hz: float, bw_hz: float = 40.0) -> float:
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
    spec = np.abs(np.fft.rfft(sig)) ** 2
    mask = (freqs >= freq_hz - bw_hz) & (freqs <= freq_hz + bw_hz)
    return float(np.mean(spec[mask])) if np.any(mask) else 0.0


def test_live_webrtc_recording_session_enhancement_and_zero_voice_ledger(tmp_path):
    """
    Simulates a 6-second live WebRTC stream (300 x 20ms chunks at 16 kHz):
      - Verifies rolling 1.0s Path A telemetry updates during stream.
      - Verifies full transient RAM concatenation & Path B 5-stage enhancement.
      - Verifies exact 6.0s length parity, tone suppression, finite output, valid RIFF PCM16 WAV bytes.
      - Verifies SQLite WAL ledger row exists and ZERO .wav files are written to exports/logs/.
    """
    sr = 16000
    chunk_samples = int(0.020 * sr)  # 20 ms = 320 samples
    total_chunks = 300               # 300 * 20 ms = 6.0 s (96,000 samples)

    mix, speech, _ = _synthesize_6s_stream_with_speech_noise_and_tone(sr=sr)
    assert len(mix) == total_chunks * chunk_samples

    test_db = str(tmp_path / "live_webrtc_audit.db")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=test_db)
    rolling_buf = RollingAudioStreamBuffer(sample_rate=sr, window_sec=2.0)

    # Check short-buffer guard (< 0.5 s returns empty array)
    rolling_buf.ingest_frame(mix[:4000], native_sr=sr)
    assert len(rolling_buf.get_full_session_audio()) == 0
    rolling_buf.clear_session_audio()

    # Stream 300 x 20 ms PCM chunks sequentially, evaluating Path A every 1.0s (50 chunks)
    rolling_predictions = []
    for idx in range(total_chunks):
        c_start = idx * chunk_samples
        frame = mix[c_start: c_start + chunk_samples]
        rolling_buf.ingest_frame(frame, native_sr=sr)
        if (idx + 1) % 50 == 0:
            entry = rolling_buf.evaluate_live_window(processor)
            assert entry is not None
            assert entry["environment"] in SCENE_CLASSES
            rolling_predictions.append(entry)

    assert len(rolling_predictions) == 6

    # Retrieve full session recording from transient RAM upon STOP
    raw_session_audio = rolling_buf.get_full_session_audio()
    assert len(raw_session_audio) == len(mix) == 96000

    # Execute Path B enhancement & transient WAV encoding
    res = processor.enhance_live_session_audio(
        raw_session_audio,
        session_telemetry=rolling_buf.get_session_telemetry(),
        session_id="webrtc_user_live"
    )

    enhanced = res["enhanced_audio"]
    assert len(enhanced) == len(raw_session_audio) == 96000
    assert res["duration_seconds"] == 6.0
    assert np.all(np.isfinite(enhanced))
    assert res["environment"] in SCENE_CLASSES
    assert res["consonant_boost_db"] >= 2.5

    # Verify 1000 Hz tone suppression and speech preservation
    in_1k_pwr = _band_power(res["raw_audio_16k"], sr, 1000.0)
    out_1k_pwr = _band_power(enhanced, sr, 1000.0)
    assert out_1k_pwr < in_1k_pwr * 0.1, "Expected 1000 Hz interference tone to be strongly attenuated"

    out_rms = float(np.sqrt(np.mean(enhanced ** 2)))
    assert out_rms > 0.05, "Speech output RMS was over-suppressed"

    # Verify valid in-memory WAV bytes (RIFF header + soundfile decode)
    for wav_key in ("raw_wav_bytes", "enhanced_wav_bytes"):
        wav_bytes = res[wav_key]
        assert isinstance(wav_bytes, (bytes, bytearray))
        assert wav_bytes[:4] == b"RIFF"
        decoded, dec_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        assert dec_sr == sr
        assert len(decoded) == len(mix)

    # Verify Zero Raw Voice Storage: SQLite WAL has metadata row, and ZERO .wav files on disk
    assert len(glob.glob(os.path.join("exports", "logs", "*.wav"))) == 0
    assert len(glob.glob(str(tmp_path / "*.wav"))) == 0

    conn = sqlite3.connect(test_db)
    cur = conn.cursor()
    cur.execute("SELECT user_id, environment, vocal_activity_ratio, status_flag FROM forensic_logs")
    rows = cur.fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] == "webrtc_user_live"
    assert rows[0][1] in SCENE_CLASSES
    assert 0.0 <= float(rows[0][2]) <= 1.0
    assert rows[0][3] == "LIVE_SESSION_ENHANCED"

    # Verify session audio flush
    rolling_buf.clear_session_audio()
    assert len(rolling_buf.get_full_session_audio()) == 0
