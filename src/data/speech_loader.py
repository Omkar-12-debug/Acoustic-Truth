import os
import glob
import random
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import soundfile as sf
import librosa


def energy_based_vad_trim(
    audio: np.ndarray,
    sr: int = 16000,
    threshold_db: float = 30.0,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0
) -> np.ndarray:
    """
    Trims leading and trailing silence where short-time energy is
    lower than threshold_db (default 30 dB) relative to peak energy.
    """
    if len(audio) == 0:
        return audio

    frame_len = int(sr * frame_ms / 1000.0)
    hop_len = int(sr * hop_ms / 1000.0)

    if len(audio) < frame_len:
        return audio

    # Extract overlapping frames
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_len)[::hop_len]
    energies = np.sum(frames ** 2, axis=1) / frame_len
    peak_energy = np.max(energies)

    if peak_energy <= 1e-12:
        return audio

    # Relative energy in decibels
    db = 10.0 * np.log10(np.maximum(energies, 1e-12) / peak_energy)
    active_indices = np.where(db >= -threshold_db)[0]

    if len(active_indices) == 0:
        return audio

    start_sample = active_indices[0] * hop_len
    end_sample = min(len(audio), active_indices[-1] * hop_len + frame_len)

    return audio[start_sample:end_sample]


class SpeechLoader:
    """
    Multilingual speech loader for clean speech data.
    Samples from LibriSpeech (70%) and Indic Hindi (30%),
    enforcing 16 kHz mono 16-bit PCM compatibility and energy VAD.
    """

    def __init__(
        self,
        librispeech_dir: str = os.path.join("data", "LibriSpeech", "dev-clean"),
        indic_dir: str = os.path.join("data", "indic_clean_hindi"),
        librispeech_ratio: float = 0.70,
        target_sr: int = 16000,
        vad_threshold_db: float = 30.0,
        random_seed: Optional[int] = None
    ):
        self.librispeech_dir = librispeech_dir
        self.indic_dir = indic_dir
        self.librispeech_ratio = librispeech_ratio
        self.target_sr = target_sr
        self.vad_threshold_db = vad_threshold_db
        self.rng = random.Random(random_seed)

        # Index LibriSpeech files
        self.librispeech_files = glob.glob(
            os.path.join(self.librispeech_dir, "**", "*.flac"),
            recursive=True
        ) + glob.glob(
            os.path.join(self.librispeech_dir, "**", "*.wav"),
            recursive=True
        )

        # Index Indic clean speech files
        self.indic_files = glob.glob(
            os.path.join(self.indic_dir, "*.wav")
        )

        if not self.librispeech_files:
            raise FileNotFoundError(f"No speech files found in {self.librispeech_dir}")
        if not self.indic_files:
            raise FileNotFoundError(f"No speech files found in {self.indic_dir}")

    def _load_audio_file(self, file_path: str) -> np.ndarray:
        audio, sr = sf.read(file_path, dtype='float32')

        # Convert to mono if multi-channel
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample if needed
        if sr != self.target_sr:
            audio = librosa.resample(
                y=audio,
                orig_sr=sr,
                target_sr=self.target_sr
            )

        return audio

    def sample_utterance(
        self,
        target_duration_sec: Optional[float] = 5.0,
        apply_vad: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Samples a clean utterance according to the 70/30 language ratio.
        Trims leading/trailing silence and ensures duration matches target_duration_sec.
        """
        use_librispeech = self.rng.random() < self.librispeech_ratio

        if use_librispeech:
            file_path = self.rng.choice(self.librispeech_files)
            origin = "librispeech_english"
            # Directory structure: speaker_id/chapter_id/filename
            parts = os.path.normpath(file_path).split(os.sep)
            speaker_id = parts[-3] if len(parts) >= 3 else "unknown"
            gender = "unknown"
        else:
            file_path = self.rng.choice(self.indic_files)
            origin = "indic_hindi"
            filename = os.path.basename(file_path)
            gender = "female" if "female" in filename else "male"
            speaker_id = f"indic_{gender}"

        audio = self._load_audio_file(file_path)

        if apply_vad:
            audio = energy_based_vad_trim(
                audio,
                sr=self.target_sr,
                threshold_db=self.vad_threshold_db
            )

        if target_duration_sec is not None:
            target_samples = int(target_duration_sec * self.target_sr)
            # If shorter than target, loop or concatenate another sample from same origin
            while len(audio) < target_samples:
                alt_path = self.rng.choice(
                    self.librispeech_files if use_librispeech else self.indic_files
                )
                alt_audio = self._load_audio_file(alt_path)
                if apply_vad:
                    alt_audio = energy_based_vad_trim(
                        alt_audio,
                        sr=self.target_sr,
                        threshold_db=self.vad_threshold_db
                    )
                if len(alt_audio) > 0:
                    audio = np.concatenate([audio, alt_audio])
                else:
                    break

            if len(audio) > target_samples:
                # Random window crop
                max_start = len(audio) - target_samples
                start = self.rng.randint(0, max_start)
                audio = audio[start:start + target_samples]

        metadata = {
            "origin": origin,
            "speaker_id": speaker_id,
            "gender": gender,
            "file_path": file_path,
            "duration_seconds": round(len(audio) / self.target_sr, 3),
            "sampling_rate": self.target_sr
        }

        return audio, metadata
