import os
import io
import glob
import pytest
import numpy as np
import scipy.signal as signal
import soundfile as sf

from src.pipeline.voice_note_processor import process_custom_voice_note


def generate_beep_plus_noise_plus_speech(duration_sec: float = 5.0, sr: int = 16000):
    """
    Generates a 5.0-second test signal combining:
      - 1000 Hz continuous beep (0.35 amplitude)
      - White background noise (0.015 amplitude)
      - Human speech signal (clean Hindi/English clip or multi-harmonic voice)
    """
    n_samples = int(duration_sec * sr)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)

    # 1. 1000 Hz Beep
    beep = (0.35 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)

    # 2. White background noise
    rng = np.random.default_rng(42)
    noise = (0.015 * rng.standard_normal(n_samples)).astype(np.float32)

    # 3. Human Speech
    speech = None
    speech_files = glob.glob(os.path.join("data", "indic_clean_hindi", "*.wav"))
    if not speech_files:
        speech_files = glob.glob(os.path.join("data", "synthetic", "clean_*.wav"))

    if speech_files:
        chunks = []
        tot = 0
        for f in speech_files:
            data, in_sr = sf.read(f, dtype='float32')
            if data.ndim > 1:
                data = data[:, 0]
            chunks.append(data)
            tot += len(data)
            if tot >= n_samples:
                break
        if tot >= n_samples:
            speech = np.concatenate(chunks)[:n_samples]

    if speech is None:
        f0 = 220.0
        prosody = 2 * np.pi * f0 * t - (15.0 / 1.5) * np.cos(2 * np.pi * 1.5 * t)
        harmonics = (
            0.30 * np.sin(prosody) +
            0.22 * np.sin(2 * prosody) +
            0.18 * np.sin(3 * prosody) +
            0.12 * np.sin(2 * np.pi * 2800.0 * t) +
            0.10 * np.sin(2 * np.pi * 3200.0 * t)
        )
        cadence = (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)) ** 2
        speech = (harmonics * cadence).astype(np.float32)

    # Scale speech RMS to ~0.15 (-16 dBFS)
    s_rms = float(np.sqrt(np.mean(speech ** 2)))
    if s_rms > 1e-4:
        speech = (speech / s_rms * 0.15).astype(np.float32)

    mix = (speech + beep + noise).astype(np.float32)
    return mix, speech, beep


def test_real_audio_enhancement_and_classification(tmp_path):
    """
    Verification test per directives:
      1. Generates 5s test signal: 1000 Hz beep + white noise mixed with human speech.
      2. Executes process_custom_voice_note().
      3. Asserts:
         - Classified environment is NOT unconditionally 'QUIET_INDOOR'.
         - The 1000 Hz beep energy in enhanced_audio is reduced by >= 15 dB.
         - The speech energy (200-4000 Hz) is preserved within 3 dB.
    """
    sr = 16000
    mix_audio, speech_audio, beep_audio = generate_beep_plus_noise_plus_speech(duration_sec=5.0, sr=sr)

    # Encode to WAV bytes
    buf = io.BytesIO()
    sf.write(buf, mix_audio, sr, format="WAV")
    buf.seek(0)
    wav_bytes = buf.getvalue()

    test_ledger = str(tmp_path / "test_real_enhancement_ledger.json")
    result = process_custom_voice_note(
        wav_bytes,
        filename="real_test_clip.wav",
        ledger_path=test_ledger
    )

    in_audio = result["input_audio_mono"]
    out_audio = result["enhanced_audio"]
    env = result["environment"]

    print(f"\n[REAL ENHANCEMENT AUDIT]")
    print(f"Classified Environment: {env} (Confidence: {result['confidence']:.3f})")
    print(f"Probabilities: {result['class_probabilities']}")

    # 1. Assert classified environment is NOT unconditionally QUIET_INDOOR
    assert env != "QUIET_INDOOR", f"Environment was erroneously hardcoded/classified as 'QUIET_INDOOR' despite loud 1000 Hz beep!"
    assert env in ["OFFICE", "STREET"], f"Expected indoor alert (OFFICE) or STREET, got {env}"

    # 2. Assert 1000 Hz beep energy is reduced by at least 15 dB
    sos_1k = signal.butter(4, [960.0, 1040.0], btype='bandpass', fs=sr, output='sos')
    in_1k = signal.sosfilt(sos_1k, in_audio.astype(np.float64))
    out_1k = signal.sosfilt(sos_1k, out_audio.astype(np.float64))

    rms_in_1k = float(np.sqrt(np.mean(in_1k ** 2) + 1e-12))
    rms_out_1k = float(np.sqrt(np.mean(out_1k ** 2) + 1e-12))
    beep_att_db = 20.0 * np.log10(rms_in_1k / rms_out_1k)

    print(f"1000 Hz Beep RMS: in = {rms_in_1k:.4f}, out = {rms_out_1k:.4f}")
    print(f"1000 Hz Beep Attenuation: {beep_att_db:.1f} dB (Requirement: >= 15.0 dB)")
    assert beep_att_db >= 15.0, f"Beep attenuation was only {beep_att_db:.1f} dB (expected >= 15.0 dB)"

    # 3. Assert speech energy (200-4000 Hz outside 1000 Hz notch) is preserved within 3 dB
    # Measure in speech passbands: [200, 850] Hz and [1150, 3800] Hz comparing against speech component
    sos_low_speech = signal.butter(4, [200.0, 850.0], btype='bandpass', fs=sr, output='sos')
    sos_high_speech = signal.butter(4, [1150.0, 3800.0], btype='bandpass', fs=sr, output='sos')

    in_speech_band = signal.sosfilt(sos_low_speech, speech_audio) + signal.sosfilt(sos_high_speech, speech_audio)
    out_speech_band = signal.sosfilt(sos_low_speech, out_audio) + signal.sosfilt(sos_high_speech, out_audio)

    rms_in_sp = float(np.sqrt(np.mean(in_speech_band ** 2) + 1e-12))
    rms_out_sp = float(np.sqrt(np.mean(out_speech_band ** 2) + 1e-12))
    speech_diff_db = abs(20.0 * np.log10(rms_out_sp / rms_in_sp))

    print(f"Speech Band (200-850 & 1150-3800 Hz) RMS: in = {rms_in_sp:.4f}, out = {rms_out_sp:.4f}")
    print(f"Speech Energy Deviation: {speech_diff_db:.2f} dB (Requirement: <= 3.0 dB)")
    assert speech_diff_db <= 3.0, f"Speech energy deviation {speech_diff_db:.2f} dB exceeds 3.0 dB threshold"

    # 4. Assert enhanced_audio is actively filtered and not identical to input
    assert not np.array_equal(in_audio, out_audio), "enhanced_audio must not be identical to input_audio"
    assert np.all(np.isfinite(out_audio)), "enhanced_audio contains NaN or Inf"
