import os
import random
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

ENVIRONMENT_TAXONOMY = {
    "TRANSIT": {
        "categories": ["train", "engine", "helicopter", "airplane"],
        "target_ids": [45, 44, 40, 46, 47]
    },
    "STREET": {
        "categories": ["car_horn", "siren", "dog", "chirping_birds"],
        "target_ids": [43, 42, 0, 14]
    },
    "OFFICE": {
        "categories": ["keyboard_typing", "mouse_click", "vacuum_cleaner", "clock_alarm"],
        "target_ids": [32, 31, 36, 37, 40, 41]
    },
    "CAFE_PUBLIC": {
        "categories": ["clapping", "laughing", "footsteps", "drinking_sipping", "glass_breaking", "can_opening", "door_wood_knock"],
        "target_ids": [22, 26, 25, 29, 39, 34, 30]
    },
    "QUIET_INDOOR": {
        "categories": ["clock_tick", "breathing", "rain", "water_drops", "wind", "crickets"],
        "target_ids": [38, 23, 10, 15, 16, 13]
    }
}


class NoiseMapper:
    """
    Environmental noise sampler mapping ESC-50 classes into the 5 core project environments:
    TRANSIT, STREET, OFFICE, CAFE_PUBLIC, QUIET_INDOOR.
    """

    def __init__(
        self,
        esc50_dir: str = os.path.join("data", "ESC-50"),
        target_sr: int = 16000,
        random_seed: Optional[int] = None
    ):
        self.esc50_dir = esc50_dir
        self.target_sr = target_sr
        self.rng = random.Random(random_seed)
        self.np_rng = np.random.default_rng(random_seed)

        # Handle alternate path names (e.g. data/ESC-50 or data/ESC-50-master)
        if not os.path.exists(self.esc50_dir):
            alt_path = os.path.join("data", "ESC-50-master")
            if os.path.exists(alt_path):
                self.esc50_dir = alt_path

        self.audio_dir = os.path.join(self.esc50_dir, "audio")
        self.meta_csv = os.path.join(self.esc50_dir, "meta", "esc50.csv")

        if not os.path.exists(self.meta_csv):
            raise FileNotFoundError(f"ESC-50 metadata not found at {self.meta_csv}")

        self.df = pd.read_csv(self.meta_csv)
        self.env_files: Dict[str, List[Dict[str, Any]]] = {}

        for env_name, config in ENVIRONMENT_TAXONOMY.items():
            cats = [c.lower() for c in config["categories"]]
            targets = config["target_ids"]

            mask = (
                self.df["category"].str.lower().isin(cats) |
                self.df["target"].isin(targets)
            )
            matched_df = self.df[mask]

            records = []
            for _, row in matched_df.iterrows():
                file_path = os.path.join(self.audio_dir, row["filename"])
                if os.path.exists(file_path):
                    records.append({
                        "filename": row["filename"],
                        "file_path": file_path,
                        "category": row["category"],
                        "target": int(row["target"]),
                        "environment": env_name
                    })

            self.env_files[env_name] = records
            if not records:
                print(f"Warning: No audio files found for environment {env_name}")

    def sample_noise(
        self,
        environment_type: str,
        duration_sec: float = 5.0
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Samples a noise clip corresponding to environment_type,
        resamples to target_sr (16 kHz mono), and adjusts length to duration_sec.
        """
        env_upper = environment_type.upper()
        if env_upper not in self.env_files and env_upper != "QUIET_INDOOR":
            raise ValueError(
                f"Unknown environment: {environment_type}. Must be one of {list(self.env_files.keys())}"
            )

        # Dedicated QUIET_INDOOR room-tone synthesis engine (< 35 dBA)
        if env_upper == "QUIET_INDOOR":
            return self.synthesize_room_tone(duration_sec=duration_sec)

        records = self.env_files[env_upper]
        if not records:
            raise RuntimeError(f"No noise clips available for environment: {env_upper}")

        record = self.rng.choice(records)
        audio, sr = sf.read(record["file_path"], dtype='float32')

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        if sr != self.target_sr:
            audio = librosa.resample(
                y=audio,
                orig_sr=sr,
                target_sr=self.target_sr
            )

        target_samples = int(duration_sec * self.target_sr)

        if len(audio) < target_samples:
            # Repeat/loop noise until target length is reached
            repeats = int(np.ceil(target_samples / len(audio)))
            audio = np.tile(audio, repeats)[:target_samples]
        elif len(audio) > target_samples:
            # Random sub-segment
            max_start = len(audio) - target_samples
            start = self.rng.randint(0, max_start)
            audio = audio[start:start + target_samples]

        metadata = {
            "environment": env_upper,
            "category": record["category"],
            "target": record["target"],
            "source_file": record["filename"],
            "duration_seconds": round(len(audio) / self.target_sr, 3),
            "sampling_rate": self.target_sr
        }

        return audio, metadata

    def synthesize_room_tone(self, duration_sec: float = 5.0) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Synthesizes calibrated quiet room-tone noise (< 35 dBA):
        Mixes low-level pink or brownian noise and pure silence frames with faint thermal floor.
        """
        num_samples = int(duration_sec * self.target_sr)
        flavor = self.rng.choice(["pink_noise", "brownian_noise", "pure_silence_floor"])

        # Low-level room tone target: < 35 dBA (typically 24.0 to 33.5 dBA)
        target_spl_dba = float(self.rng.uniform(24.0, 33.5))
        # SPL = 20 * log10(rms + 1e-6) + 100.0 => target_rms = 10 ** ((SPL - 100) / 20)
        target_rms = float(10.0 ** ((target_spl_dba - 100.0) / 20.0))

        if flavor == "pink_noise":
            white = self.np_rng.standard_normal(num_samples)
            X = np.fft.rfft(white)
            f = np.arange(1, len(X) + 1)
            X = X / np.sqrt(f)
            raw = np.fft.irfft(X, n=num_samples)
        elif flavor == "brownian_noise":
            white = self.np_rng.standard_normal(num_samples)
            raw = np.cumsum(white)
        else:
            # Pure silence with faint thermal floor
            raw = self.np_rng.standard_normal(num_samples) * 0.05

        raw = raw - np.mean(raw)
        curr_rms = np.sqrt(np.mean(raw ** 2) + 1e-12)
        audio = (raw / curr_rms * target_rms).astype(np.float32)

        metadata = {
            "environment": "QUIET_INDOOR",
            "category": flavor,
            "target": 99,
            "source_file": f"synthetic_{flavor}.wav",
            "duration_seconds": round(len(audio) / self.target_sr, 3),
            "sampling_rate": self.target_sr,
            "synthesized_spl_dba": round(target_spl_dba, 2)
        }
        return audio, metadata


_global_noise_mapper: Optional[NoiseMapper] = None

def sample_noise(
    environment_type: str,
    duration_sec: float = 5.0,
    esc50_dir: str = os.path.join("data", "ESC-50")
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Module-level helper to sample noise for the specified environment type.
    """
    global _global_noise_mapper
    if _global_noise_mapper is None:
        _global_noise_mapper = NoiseMapper(esc50_dir=esc50_dir)
    return _global_noise_mapper.sample_noise(environment_type, duration_sec)
