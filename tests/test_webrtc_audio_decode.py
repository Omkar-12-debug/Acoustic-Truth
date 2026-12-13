import io
import av
import numpy as np
import pytest
import soundfile as sf
import scipy.signal as signal

from src.pipeline.voice_note_processor import (
    VoiceNoteProcessor,
    RollingAudioStreamBuffer,
    decode_av_audio_frame,
)


def _make_packed_stereo_s16_frame(sine_freq: float = 440.0, amp_int16: int = 10000, sr: int = 48000, duration_s: float = 0.020, phase_offset: float = 0.0) -> av.AudioFrame:
    """Builds a real PyAV 48 kHz packed stereo int16 AudioFrame with shape (1, samples * 2)."""
    n_samples = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False) + phase_offset
    ch = np.round(amp_int16 * np.sin(2.0 * np.pi * sine_freq * t)).astype(np.int16)
    interleaved = np.empty((1, n_samples * 2), dtype=np.int16)
    interleaved[0, 0::2] = ch
    interleaved[0, 1::2] = ch

    frame = av.AudioFrame.from_ndarray(interleaved, format="s16", layout="stereo")
    frame.sample_rate = sr
    return frame


def test_decode_av_audio_frame_packed_stereo_48khz_s16():
    """
    Verifies packed stereo int16 PyAV frame (48 kHz, shape=(1, 1920), 20ms of 440 Hz sine @ amp 10000):
      1. Output length is exactly 320 samples (20 ms at 16 kHz, NOT 640 or 960).
      2. Peak amplitude is ~0.305 (strictly < 1.0, NOT 10000).
      3. Dominant FFT frequency is 440 Hz (proving zero 2x pitch-drop / growling).
    """
    frame = _make_packed_stereo_s16_frame(sine_freq=440.0, amp_int16=10000, sr=48000, duration_s=0.020)
    assert frame.to_ndarray().shape == (1, 1920)
    assert frame.format.is_planar is False
    assert len(frame.layout.channels) == 2

    decoded = decode_av_audio_frame(frame, target_sr=16000)
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    assert len(decoded) == 320

    peak = float(np.max(np.abs(decoded)))
    assert peak < 1.0
    assert peak == pytest.approx(10000.0 / 32767.0, abs=0.03)

    # Concatenate 25 contiguous 20 ms frames (500 ms = 8000 samples @ 16 kHz) for sharp 2 Hz FFT bin resolution
    chunks = []
    for k in range(25):
        f_k = _make_packed_stereo_s16_frame(
            sine_freq=440.0,
            amp_int16=10000,
            sr=48000,
            duration_s=0.020,
            phase_offset=k * 0.020,
        )
        chunks.append(decode_av_audio_frame(f_k, target_sr=16000))
    sig_500ms = np.concatenate(chunks)
    assert len(sig_500ms) == 8000

    freqs = np.fft.rfftfreq(len(sig_500ms), d=1.0 / 16000.0)
    mags = np.abs(np.fft.rfft(sig_500ms))
    dom_freq = float(freqs[int(np.argmax(mags))])
    assert dom_freq == pytest.approx(440.0, abs=4.0)


def test_decode_av_audio_frame_planar_and_mono_layouts():
    """Verifies planar stereo fltp (2, 960) and packed mono s16 (1, 960) decode cleanly to 320 samples."""
    sr = 48000
    n_samples = 960
    t = np.linspace(0.0, 0.020, n_samples, endpoint=False)

    # Planar stereo float32 (fltp)
    fltp_arr = np.vstack([
        0.4 * np.sin(2.0 * np.pi * 440.0 * t),
        0.4 * np.sin(2.0 * np.pi * 440.0 * t),
    ]).astype(np.float32)
    fltp_frame = av.AudioFrame.from_ndarray(fltp_arr, format="fltp", layout="stereo")
    fltp_frame.sample_rate = sr
    out_fltp = decode_av_audio_frame(fltp_frame, target_sr=16000)
    assert len(out_fltp) == 320
    assert float(np.max(np.abs(out_fltp))) == pytest.approx(0.4, abs=0.03)

    # Mono int16 (s16)
    mono_arr = np.round(8000 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16).reshape(1, -1)
    mono_frame = av.AudioFrame.from_ndarray(mono_arr, format="s16", layout="mono")
    mono_frame.sample_rate = sr
    out_mono = decode_av_audio_frame(mono_frame, target_sr=16000)
    assert len(out_mono) == 320
    assert float(np.max(np.abs(out_mono))) == pytest.approx(8000.0 / 32767.0, abs=0.03)


def test_webrtc_quiet_room_s16_spl_and_spectrogram_bounds(tmp_path):
    """
    Verifies that a 1.0s quiet-room 48 kHz packed stereo int16 stream (~ +-25 PCM counts):
      - Decodes via decode_av_audio_frame without +40 dB unscaled gain.
      - Reports ambient_spl_db cleanly in 30-45 dBA (NOT 100.0 dBA) and QUIET_INDOOR.
      - Produces float32 [-0.99, 0.99] PCM16 WAV bytes and spectrum <= 0 dB.
    """
    rng = np.random.default_rng(11)
    sr = 48000
    n_samples = 960  # 20 ms
    buf = RollingAudioStreamBuffer(sample_rate=16000, window_sec=2.0)
    processor = VoiceNoteProcessor(sample_rate=16000, ledger_path=str(tmp_path / "quiet_decode.db"))

    # Feed 50 x 20ms packed stereo s16 frames (1.0s) with faint mic noise (~ std 25 int16 counts -> -62 dBFS -> ~38 dBA)
    for _ in range(50):
        noise_ch = np.clip(np.round(rng.normal(0.0, 25.0, size=n_samples)), -32768, 32767).astype(np.int16)
        packed = np.empty((1, n_samples * 2), dtype=np.int16)
        packed[0, 0::2] = noise_ch
        packed[0, 1::2] = noise_ch
        frame = av.AudioFrame.from_ndarray(packed, format="s16", layout="stereo")
        frame.sample_rate = sr
        buf.ingest_decoded(decode_av_audio_frame(frame, target_sr=16000))

    telemetry = buf.evaluate_live_window(processor)
    assert telemetry is not None
    assert telemetry["environment"] == "QUIET_INDOOR"
    assert 30.0 <= telemetry["ambient_spl_db"] <= 45.0, f"Unexpected SPL: {telemetry['ambient_spl_db']}"

    raw_session = buf.get_full_session_audio()
    assert len(raw_session) == 16000
    assert float(np.max(np.abs(raw_session))) < 0.05

    # Verify spectrogram spectrum power stays <= 0 dB
    _, _, sxx = signal.spectrogram(raw_session, fs=16000, nperseg=512, noverlap=256, scaling="spectrum")
    sxx_db = 10.0 * np.log10(sxx + 1e-10)
    assert float(np.max(sxx_db)) <= 0.0

    # Verify clean PCM16 WAV encoding bounds
    res = processor.enhance_live_session_audio(raw_session, session_telemetry=buf.get_session_telemetry(), session_id="quiet_webrtc")
    decoded_raw, _ = sf.read(io.BytesIO(res["raw_wav_bytes"]), dtype="float32")
    decoded_enh, _ = sf.read(io.BytesIO(res["enhanced_wav_bytes"]), dtype="float32")
    assert float(np.max(np.abs(decoded_raw))) < 0.05
    assert float(np.max(np.abs(decoded_enh))) < 0.05
