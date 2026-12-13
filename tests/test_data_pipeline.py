import os
import json
import tempfile
import pytest
import numpy as np
import soundfile as sf
import pyroomacoustics as pra

from src.data.speech_loader import SpeechLoader, energy_based_vad_trim
from src.data.noise_mapper import NoiseMapper, ENVIRONMENT_TAXONOMY
from src.data.spatial_mixer import SpatialRIRSimulator
from src.data.generate_dataset import generate_synthetic_dataset


def test_energy_based_vad():
    """Verify that energy VAD correctly trims leading and trailing silence."""
    sr = 16000
    # 1 second of silence, 1 second of tone, 1 second of silence
    silence_leading = np.zeros(sr, dtype=np.float32)
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    silence_trailing = np.zeros(sr, dtype=np.float32)
    signal = np.concatenate([silence_leading, tone, silence_trailing])

    trimmed = energy_based_vad_trim(signal, sr=sr, threshold_db=30.0)
    trimmed_duration = len(trimmed) / sr

    # Tone duration is 1.0s, trimmed should be close to 1.0s (+/- 0.05s frame boundary)
    assert 0.95 <= trimmed_duration <= 1.10
    assert len(trimmed) < len(signal)


def test_speech_loader_format():
    """Verify speech loader returns 16 kHz mono audio with valid origins."""
    loader = SpeechLoader()
    audio, meta = loader.sample_utterance(target_duration_sec=2.0)

    assert isinstance(audio, np.ndarray)
    assert audio.ndim == 1  # Strictly mono
    assert len(audio) == 2 * 16000  # Exactly 2 seconds at 16 kHz
    assert meta["sampling_rate"] == 16000
    assert meta["origin"] in ["librispeech_english", "indic_hindi"]
    assert "file_path" in meta


def test_noise_mapper_taxonomy():
    """Verify all 5 environments can be sampled and match 16 kHz mono duration."""
    mapper = NoiseMapper()
    for env in ENVIRONMENT_TAXONOMY.keys():
        audio, meta = mapper.sample_noise(environment_type=env, duration_sec=2.0)
        assert isinstance(audio, np.ndarray)
        assert audio.ndim == 1  # Mono
        assert len(audio) == 2 * 16000
        assert meta["sampling_rate"] == 16000
        assert meta["environment"] == env
        assert "category" in meta


def test_spatial_alignment_itd():
    """
    Verify multi-channel spatial alignment:
    Check that inter-channel time differences (ITD) between mic 0 and mic 2
    match theoretical acoustic flight time for 85 mm separation (~0.25 ms).
    """
    sr = 16000
    speed_of_sound = 343.0  # m/s
    diameter_m = 0.085      # 85 mm separation between opposite mics in 42.5 mm radius circle
    theoretical_itd_sec = diameter_m / speed_of_sound
    theoretical_itd_ms = theoretical_itd_sec * 1000.0  # ~0.248 ms
    theoretical_samples = theoretical_itd_sec * sr      # ~3.96 samples

    # Construct RIR room with array
    sim = SpatialRIRSimulator(target_sr=sr)
    room = pra.ShoeBox(
        sim.room_dim,
        fs=sr,
        materials=pra.Material(0.2),
        max_order=1
    )
    room.add_microphone_array(sim.mic_array_coords)
    # Speech source at theta_s = 0° (in line with mic 0 and mic 2 along x-axis)
    room.add_source(sim.speech_pos)
    room.compute_rir()

    rir_mic0 = room.rir[0][0]
    rir_mic2 = room.rir[2][0]

    direct_peak0 = np.argmax(np.abs(rir_mic0))
    direct_peak2 = np.argmax(np.abs(rir_mic2))

    measured_sample_delay = direct_peak2 - direct_peak0
    measured_delay_ms = (measured_sample_delay / sr) * 1000.0

    # Theoretical ITD is ~0.248 ms (3.96 samples at 16 kHz).
    # Measured sample delay must be 4 samples (0.25 ms), within 0.05 ms tolerance.
    assert abs(measured_delay_ms - theoretical_itd_ms) < 0.05
    assert measured_sample_delay in [3, 4, 5]


def test_dataset_generation_and_audio_validity():
    """Verify dataset generation outputs valid 16 kHz PCM WAVs and valid manifest."""
    with tempfile.TemporaryDirectory() as tmpdir:
        num_test_samples = 3
        manifest_path = generate_synthetic_dataset(
            num_samples=num_test_samples,
            output_dir=tmpdir,
            duration_sec=1.5,
            seed=123
        )

        assert os.path.exists(manifest_path)
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)

        assert manifest_data["total_samples"] == num_test_samples
        assert len(manifest_data["samples"]) == num_test_samples

        for sample_meta in manifest_data["samples"]:
            mix_full_path = os.path.join(tmpdir, sample_meta["mixture_file"])
            ref_full_path = os.path.join(tmpdir, sample_meta["clean_ref_file"])

            assert os.path.exists(mix_full_path)
            assert os.path.exists(ref_full_path)

            # Inspect 4-channel mixture
            mix_info = sf.info(mix_full_path)
            assert mix_info.samplerate == 16000
            assert mix_info.channels == 4
            assert mix_info.subtype == 'PCM_16'
            assert abs(mix_info.duration - 1.5) < 0.1

            # Inspect 1-channel clean reference
            ref_info = sf.info(ref_full_path)
            assert ref_info.samplerate == 16000
            assert ref_info.channels == 1
            assert ref_info.subtype == 'PCM_16'
            assert abs(ref_info.duration - 1.5) < 0.1
