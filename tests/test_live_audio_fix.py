import os
import io
from typing import Tuple
import pytest
import numpy as np
import soundfile as sf
import torch

from src.pipeline.voice_note_processor import VoiceNoteProcessor
from src.efm.model import SCENE_CLASSES


def generate_tone_plus_speech_clip(sr: int = 16000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates a 15-second test clip:
      - 0.0s to 5.0s: 1000 Hz continuous tonal interference / alert beep
      - 5.0s to 15.0s: 10 seconds of multi-harmonic speech-like signal
    Returns:
      - full_audio: complete 15s signal
      - tone_part: 5s pure tone signal
      - voice_part: 10s speech signal
    """
    # 1. 5.0s Tone / Drone Segment at 1000 Hz
    t_tone = np.linspace(0, 5.0, int(5.0 * sr), endpoint=False)
    tone_part = 0.5 * np.sin(2 * np.pi * 1000.0 * t_tone)  # -6 dBFS tone

    # 2. 10.0s Speech Segment: Load clean speech clips if available
    target_voice_samples = int(10.0 * sr)
    voice_part = None

    import glob
    indic_files = glob.glob(os.path.join("data", "indic_clean_hindi", "*.wav"))
    if not indic_files:
        indic_files = glob.glob(os.path.join("data", "synthetic", "clean_*.wav"))

    if indic_files:
        audio_chunks = []
        total_len = 0
        for f in indic_files:
            data, in_sr = sf.read(f, dtype='float32')
            if data.ndim > 1:
                data = data[:, 0]
            audio_chunks.append(data)
            total_len += len(data)
            if total_len >= target_voice_samples:
                break
        if total_len >= target_voice_samples:
            voice_part = np.concatenate(audio_chunks)[:target_voice_samples]

    if voice_part is None:
        t_voice = np.linspace(0, 10.0, target_voice_samples, endpoint=False)
        f0 = 200.0
        prosody_phase = 2 * np.pi * f0 * t_voice - (25.0 / 1.5) * np.cos(2 * np.pi * 1.5 * t_voice)
        vowel = sum(0.3 / (k**0.7) * np.sin(k * prosody_phase) for k in range(1, 10))
        syllabic_envelope = (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t_voice)) ** 2
        voice_part = (vowel * syllabic_envelope).astype(np.float32)

    full_audio = np.concatenate([tone_part, voice_part]).astype(np.float32)
    return full_audio, tone_part, voice_part


def test_live_audio_enhancement_and_speech_preservation(tmp_path):
    """
    Comprehensive verification for the live audio hotfix:
      1. Speech Over-Suppression / State Saturation Resolution:
         Verifies that voice after 5s and 10s is NOT zeroed out, and output voice RMS >= 70% of input.
      2. Tonal Noise Suppression:
         Verifies that continuous 1000 Hz drone/beep is suppressed to <= 20% RMS.
      3. Finite & Non-zero Output:
         Verifies np.all(np.isfinite(output)) with zero NaN or zeroed-out sample blocks.
      4. Forensic Scene Recalibration:
         Verifies tone is NOT spuriously misclassified as 'STREET'.
    """
    sr = 16000
    full_audio, tone_part, voice_part = generate_tone_plus_speech_clip(sr=sr)

    # Convert to WAV bytes in memory
    buf = io.BytesIO()
    sf.write(buf, full_audio, sr, format="WAV")
    buf.seek(0)
    wav_bytes = buf.getvalue()

    test_ledger = str(tmp_path / "live_audio_audit.json")
    processor = VoiceNoteProcessor(sample_rate=sr, ledger_path=test_ledger)

    result = processor.process_voice_note(
        wav_bytes,
        filename="live_mic_15s_test.wav",
        session_id="hotfix_test_session"
    )

    enhanced = result["enhanced_audio"]
    input_norm = result["input_audio_mono"]

    # 1. Output dimension checks
    assert len(enhanced) == len(input_norm), "Enhanced output length must match input"
    assert np.all(np.isfinite(enhanced)), "Enhanced audio contains NaN or Inf values"

    # 2. Tone and Voice segment split (5s = 80000 samples)
    split_idx = int(5.0 * sr)
    in_tone = input_norm[:split_idx]
    in_voice = input_norm[split_idx:]
    out_tone = enhanced[:split_idx]
    out_voice = enhanced[split_idx:]

    rms_in_tone = float(np.sqrt(np.mean(in_tone ** 2)))
    rms_out_tone = float(np.sqrt(np.mean(out_tone ** 2)))

    rms_in_voice = float(np.sqrt(np.mean(in_voice ** 2)))
    rms_out_voice = float(np.sqrt(np.mean(out_voice ** 2)))

    tone_ratio = rms_out_tone / (rms_in_tone + 1e-8)
    voice_ratio = rms_out_voice / (rms_in_voice + 1e-8)

    print(f"\n[HOTFIX VERIFICATION]")
    print(f"Tone segment RMS: input = {rms_in_tone:.4f}, output = {rms_out_tone:.4f}, ratio = {tone_ratio * 100:.1f}%")
    print(f"Voice segment RMS: input = {rms_in_voice:.4f}, output = {rms_out_voice:.4f}, ratio = {voice_ratio * 100:.1f}%")

    # Directive requirement: Noise RMS <= 20% suppressed (attenuated by >= 14 dB)
    assert tone_ratio <= 0.20, f"Tone noise suppression failed: remaining RMS ratio was {tone_ratio * 100:.1f}% (expected <= 20%)"

    # Directive requirement: Voice RMS >= 70% preserved (speech formants NOT muted or zeroed out)
    assert voice_ratio >= 0.70, f"Voice preservation failed: preserved RMS ratio was {voice_ratio * 100:.1f}% (expected >= 70%)"

    # 3. No active speech zeroing: for any 0.5s block where input speech is active (RMS > 0.02),
    # output must remain active and not flattened to zero
    block_size = 8000
    for b_idx in range(0, len(out_voice) - block_size, block_size):
        in_block = in_voice[b_idx : b_idx + block_size]
        out_block = out_voice[b_idx : b_idx + block_size]
        in_rms = float(np.sqrt(np.mean(in_block ** 2)))
        out_rms = float(np.sqrt(np.mean(out_block ** 2)))
        if in_rms > 0.02:
            assert out_rms > 0.01, f"Active speech block at {b_idx / sr:.1f}s was suppressed (in_rms={in_rms:.4f}, out_rms={out_rms:.4f})"

    # 4. Check that no contiguous blocks of active speech are zeroed out (no 1000+ sample flatlines)
    active_in = np.abs(in_voice) > 0.01
    zeroed_out = active_in & (np.abs(out_voice) < 1e-6)
    # Check max contiguous run of zeroed active speech samples
    zeroed_diff = np.diff(np.concatenate(([0], zeroed_out.view(np.int8), [0])))
    run_starts = np.where(zeroed_diff == 1)[0]
    run_ends = np.where(zeroed_diff == -1)[0]
    run_lengths = run_ends - run_starts
    max_zero_run = int(np.max(run_lengths)) if len(run_lengths) > 0 else 0
    assert max_zero_run < 100, f"Detected contiguous zeroed block of {max_zero_run} active speech samples (expected < 100)"

    # 5. Environment classification calibration check:
    # A continuous tone / alert must NOT be classified as STREET
    predicted_env = result["environment"]
    print(f"Predicted Environment: {predicted_env} (Confidence: {result['confidence']:.3f})")
    assert predicted_env != "STREET", f"Tonal alert misclassified as 'STREET': predicted {predicted_env}"
