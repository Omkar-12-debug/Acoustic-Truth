import os
import io
import glob
import pytest
import numpy as np
import soundfile as sf

from src.pipeline.voice_note_processor import VoiceNoteProcessor
from src.evaluation.verify_ledger import AuditLedgerVerifier


def generate_18s_test_recording(sr: int = 16000):
    """
    Synthesizes an 18-second audio clip:
      - 0.0s to 5.0s (80000 samples): Continuous 1000 Hz alert tone / drone
      - 5.0s to 18.0s (208000 samples = 13.0s): Active speech voice segment
    """
    total_samples = int(18.0 * sr)
    tone_samples = int(5.0 * sr)
    voice_samples = total_samples - tone_samples

    # 1. 0.0s to 5.0s: 1000 Hz tonal interference
    t_tone = np.linspace(0, 5.0, tone_samples, endpoint=False)
    tone_part = (0.5 * np.sin(2 * np.pi * 1000.0 * t_tone)).astype(np.float32)

    # 2. 5.0s to 18.0s: 13.0s Speech segment (load clean speech if present)
    voice_part = None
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
            if tot >= voice_samples:
                break
        if tot >= voice_samples:
            voice_part = np.concatenate(chunks)[:voice_samples]

    if voice_part is None:
        t_voice = np.linspace(0, 13.0, voice_samples, endpoint=False)
        f0 = 200.0
        prosody = 2 * np.pi * f0 * t_voice - (20.0 / 1.5) * np.cos(2 * np.pi * 1.5 * t_voice)
        harmonics = (
            0.35 * np.sin(prosody) +
            0.25 * np.sin(2 * prosody) +
            0.20 * np.sin(4 * prosody) +
            0.15 * np.sin(6 * prosody) +
            0.12 * np.sin(2 * np.pi * 2800.0 * t_voice)
        )
        cadence = (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t_voice)) ** 2
        voice_part = (harmonics * cadence).astype(np.float32)

    # Normalize voice portion so RMS is ~0.15-0.25
    v_rms = float(np.sqrt(np.mean(voice_part ** 2)))
    if v_rms > 1e-4:
        voice_part = (voice_part / v_rms * 0.20).astype(np.float32)

    full_clip = np.concatenate([tone_part, voice_part]).astype(np.float32)
    return full_clip, tone_part, voice_part


def test_emergency_18s_audio_processing_and_voice_preservation(tmp_path):
    """
    CRITICAL EMERGENCY TEST:
      1. Ingest an 18-second audio file.
      2. Assert output length matches input length (18s = 288000 samples).
      3. Assert RMS energy from 5.0s to 18.0s is within 3 dB of the input vocal segment
         and strictly > 0.05 (proves seconds 5-18 are preserved, NOT zeroed out).
      4. Assert zero NaN or Inf values in the output array.
      5. Assert classification does not fall back to 'STREET'.
    """
    sr = 16000
    audio_18s, tone_part, voice_part = generate_18s_test_recording(sr=sr)

    # Convert to WAV bytes in memory
    buf = io.BytesIO()
    sf.write(buf, audio_18s, sr, format="WAV")
    buf.seek(0)
    wav_bytes = buf.getvalue()

    test_ledger = str(tmp_path / "emergency_audit.json")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=test_ledger)

    result = processor.process_voice_note(
        wav_bytes,
        filename="emergency_18s_recording.wav",
        session_id="emergency_demo_session"
    )

    enhanced = result["enhanced_audio"]
    input_norm = result["input_audio_mono"]

    # 1. Output length parity check (18.0 seconds = 288,000 samples)
    expected_len = int(18.0 * sr)
    assert len(enhanced) == expected_len, f"Expected {expected_len} samples, got {len(enhanced)}"
    assert len(enhanced) == len(input_norm), "Output length does not match input length"

    # 2. Assert zero NaN or Inf values
    assert np.all(np.isfinite(enhanced)), "Enhanced audio contains NaN or Inf values"

    # 3. Analyze 5.0s to 18.0s vocal segment
    split_idx = int(5.0 * sr)  # 80000 samples
    in_voice = input_norm[split_idx:]
    out_voice = enhanced[split_idx:]

    rms_in_voice = float(np.sqrt(np.mean(in_voice ** 2)))
    rms_out_voice = float(np.sqrt(np.mean(out_voice ** 2)))

    # Compute dB ratio between enhanced voice and input voice
    db_diff = abs(20.0 * np.log10(rms_out_voice / (rms_in_voice + 1e-12)))

    print(f"\n[EMERGENCY RESCUE AUDIT]")
    print(f"Total Duration: {len(enhanced) / sr:.1f}s ({len(enhanced)} samples)")
    print(f"Input Voice RMS (5-18s):  {rms_in_voice:.4f}")
    print(f"Output Voice RMS (5-18s): {rms_out_voice:.4f}")
    print(f"Voice Segment dB Difference: {db_diff:.2f} dB (limit: <= 3.0 dB)")
    print(f"Environment Classification: {result['environment']} (Confidence: {result['confidence']:.3f})")

    # Assert RMS energy is strictly > 0.05
    assert rms_out_voice > 0.05, f"Voice was muted/zeroed out: RMS was {rms_out_voice:.4f} (must be > 0.05)"

    # Assert RMS energy is within 3 dB of the input vocal segment
    assert db_diff <= 3.0, f"Voice energy deviated by {db_diff:.2f} dB (must be within 3 dB)"

    # 4. Check Tone Suppression (0.0s to 5.0s)
    in_tone = input_norm[:split_idx]
    out_tone = enhanced[:split_idx]
    rms_in_tone = float(np.sqrt(np.mean(in_tone ** 2)))
    rms_out_tone = float(np.sqrt(np.mean(out_tone ** 2)))
    tone_ratio = rms_out_tone / (rms_in_tone + 1e-12)
    print(f"Tone RMS (0-5s): in={rms_in_tone:.4f}, out={rms_out_tone:.4f}, ratio={tone_ratio*100:.1f}%")
    assert tone_ratio <= 0.25, f"Tone suppression failed: ratio was {tone_ratio*100:.1f}%"

    # 5. Assert scene classification is not erroneously STREET
    assert result["environment"] != "STREET", f"Quiet room / alert tone misclassified as 'STREET': {result['environment']}"

    # 6. Verify audit ledger entry was created
    assert os.path.exists(test_ledger)
    verifier = AuditLedgerVerifier(key_path="secret_key.bin")
    verif = verifier.verify_file(test_ledger)
    assert verif["valid"] is True
    assert verif["verified_records"] >= 1

