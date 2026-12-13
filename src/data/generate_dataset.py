import os
import sys
import json
import random
import argparse
from typing import Dict, Any, List
import numpy as np
import soundfile as sf
from tqdm import tqdm

# Ensure UTF-8 output on Windows consoles
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.data.speech_loader import SpeechLoader
from src.data.noise_mapper import NoiseMapper, ENVIRONMENT_TAXONOMY
from src.data.spatial_mixer import SpatialRIRSimulator


def generate_synthetic_dataset(
    num_samples: int = 1000,
    output_dir: str = os.path.join("data", "synthetic"),
    duration_sec: float = 5.0,
    seed: int = 42
) -> str:
    """
    Orchestrates the generation of the synthetic spatial acoustic dataset:
      - 70% LibriSpeech / 30% Indic Hindi speech
      - 5-environment ESC-50 noise taxonomy
      - ReSpeaker 4-channel circular array (r=42.5mm) in randomized RT60 shoebox rooms
      - SNRs in {-5, 0, 5, 10, 15, 20} dB
      - Outputs 4-channel interleaved mixtures, 1-channel clean reference, and dataset_manifest.json
    """
    os.makedirs(output_dir, exist_ok=True)
    mixture_dir = os.path.join(output_dir, "mixture")
    clean_ref_dir = os.path.join(output_dir, "clean_ref")
    os.makedirs(mixture_dir, exist_ok=True)
    os.makedirs(clean_ref_dir, exist_ok=True)

    print("=" * 70)
    print("Project SANATAN KALKI - Acoustic Truth: Synthetic Dataset Generation")
    print(f"Target Samples:     {num_samples}")
    print(f"Sample Duration:    {duration_sec} seconds (16 kHz)")
    print(f"Output Directory:   {output_dir}")
    print(f"Microphone Array:   4-channel circular (ReSpeaker HAT, r=42.5mm)")
    print(f"Speech Ratio:       70% LibriSpeech / 30% Indic Hindi")
    print(f"Environments:       {list(ENVIRONMENT_TAXONOMY.keys())}")
    print("=" * 70)

    # Initialize modules
    speech_loader = SpeechLoader(random_seed=seed)
    noise_mapper = NoiseMapper(random_seed=seed)
    spatial_sim = SpatialRIRSimulator(random_seed=seed)

    env_names = list(ENVIRONMENT_TAXONOMY.keys())
    if num_samples == 1200:
        env_pool = ["QUIET_INDOOR"] * 300 + ["TRANSIT"] * 225 + ["STREET"] * 225 + ["OFFICE"] * 225 + ["CAFE_PUBLIC"] * 225
        rng = random.Random(seed)
        rng.shuffle(env_pool)
    else:
        env_pool = [env_names[i % len(env_names)] for i in range(num_samples)]

    manifest_records: List[Dict[str, Any]] = []

    pbar = tqdm(total=num_samples, desc="Generating Synthetic Samples")

    for idx in range(1, num_samples + 1):
        # 1. Sample clean speech
        speech_audio, speech_meta = speech_loader.sample_utterance(
            target_duration_sec=duration_sec
        )

        # 2. Cycle or sample environmental noise
        chosen_env = env_pool[idx - 1]
        noise_audio, noise_meta = noise_mapper.sample_noise(
            environment_type=chosen_env,
            duration_sec=duration_sec
        )

        # 3. Simulate spatial acoustic mixture
        mixture_4ch, clean_ref_1ch, sample_manifest = spatial_sim.generate_sample(
            speech_audio=speech_audio,
            speech_meta=speech_meta,
            noise_audio=noise_audio,
            noise_meta=noise_meta
        )

        # Standardized file names
        mix_filename = f"sample_{idx:05d}_mixture.wav"
        ref_filename = f"sample_{idx:05d}_clean_ref.wav"

        mix_path = os.path.join(mixture_dir, mix_filename)
        ref_path = os.path.join(clean_ref_dir, ref_filename)

        # Also save top-level symlink/copy or reference paths
        sf.write(mix_path, mixture_4ch, 16000, subtype='PCM_16')
        sf.write(ref_path, clean_ref_1ch, 16000, subtype='PCM_16')

        sample_manifest["sample_id"] = idx
        sample_manifest["mixture_file"] = os.path.join("mixture", mix_filename)
        sample_manifest["clean_ref_file"] = os.path.join("clean_ref", ref_filename)

        manifest_records.append(sample_manifest)
        pbar.update(1)

    pbar.close()

    # Save dataset_manifest.json
    manifest_path = os.path.join(output_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "project": "SANATAN KALKI - Acoustic Truth",
                "phase": "Phase 1 - Acoustic Data Engineering & 4-Channel Spatial RIR Pipeline",
                "total_samples": num_samples,
                "sampling_rate": 16000,
                "duration_seconds": duration_sec,
                "array_geometry": {
                    "type": "circular",
                    "num_mics": 4,
                    "radius_m": 0.0425,
                    "description": "ReSpeaker 4-Mic Array HAT (radius = 42.5 mm)"
                },
                "samples": manifest_records
            },
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("Synthetic dataset generation complete!")
    print(f"Total samples generated: {num_samples}")
    print(f"Mixtures folder:         {mixture_dir}")
    print(f"Clean reference folder:  {clean_ref_dir}")
    print(f"Dataset manifest:        {manifest_path}")
    print("=" * 70)

    return manifest_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate 4-channel spatial synthetic acoustic dataset for Acoustic Truth."
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1000,
        help="Number of synthetic audio samples to generate (default: 1000)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join("data", "synthetic"),
        help="Target directory for generated dataset (default: data/synthetic)"
    )
    parser.add_argument(
        "--duration_sec",
        type=float,
        default=5.0,
        help="Duration of each audio sample in seconds (default: 5.0)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )

    args = parser.parse_args()

    generate_synthetic_dataset(
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        duration_sec=args.duration_sec,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
