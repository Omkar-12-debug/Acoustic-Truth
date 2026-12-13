import os
import random
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import scipy.signal as signal
import soundfile as sf
import pyroomacoustics as pra

from src.data.speech_loader import SpeechLoader
from src.data.noise_mapper import NoiseMapper, ENVIRONMENT_TAXONOMY


class SpatialRIRSimulator:
    """
    Simulates 4-channel circular microphone array recordings matching the ReSpeaker HAT geometry
    (radius = 42.5 mm) in shoebox rooms with dynamic reverberation (RT60 in [0.25, 0.65] s)
    and mixes directional speech and peripheral environmental noise across dynamic SNRs.
    """

    SNR_CANDIDATES = [-5, 0, 5, 10, 15, 20]
    NOISE_ANGLES_DEG = [90.0, 180.0, 270.0]

    def __init__(
        self,
        room_dim: List[float] = [6.0, 5.0, 3.0],
        array_center: List[float] = [3.0, 2.5, 1.2],
        array_radius: float = 0.0425,
        num_mics: int = 4,
        speech_angle_deg: float = 0.0,
        speech_dist: float = 0.8,
        noise_dist: float = 2.0,
        target_sr: int = 16000,
        random_seed: Optional[int] = None
    ):
        self.room_dim = np.array(room_dim, dtype=np.float64)
        self.array_center = np.array(array_center, dtype=np.float64)
        self.array_radius = array_radius
        self.num_mics = num_mics
        self.speech_angle_deg = speech_angle_deg
        self.speech_dist = speech_dist
        self.noise_dist = noise_dist
        self.target_sr = target_sr
        self.rng = random.Random(random_seed)
        self.np_rng = np.random.default_rng(random_seed)

        # Build 4-mic circular array geometry
        # phi_m = m * 2pi / 4 for m in {0, 1, 2, 3} (0°, 90°, 180°, 270°)
        mic_2d = pra.circular_2D_array(
            center=self.array_center[:2],
            M=self.num_mics,
            phi0=0.0,
            radius=self.array_radius
        )
        self.mic_array_coords = np.vstack([
            mic_2d,
            np.full((1, self.num_mics), self.array_center[2])
        ])

        # Speech source position (forward listening cone: theta_s = 0 deg, dist = 0.8 m)
        theta_s_rad = np.radians(self.speech_angle_deg)
        self.speech_pos = np.array([
            self.array_center[0] + self.speech_dist * np.cos(theta_s_rad),
            self.array_center[1] + self.speech_dist * np.sin(theta_s_rad),
            self.array_center[2]
        ], dtype=np.float64)

        # Cache precomputed RIR pairs: key -> (rir_speech_list, rir_noise_list)
        self._rir_cache: Dict[Tuple[float, float], Tuple[List[np.ndarray], List[np.ndarray]]] = {}

    def generate_sample(
        self,
        speech_audio: np.ndarray,
        speech_meta: Dict[str, Any],
        noise_audio: np.ndarray,
        noise_meta: Dict[str, Any],
        snr_db: Optional[float] = None,
        rt60: Optional[float] = None,
        noise_angle_deg: Optional[float] = None,
        target_samples: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Simulates room impulse responses, convolves clean speech and noise,
        scales noise to target SNR, and produces:
          - 4-channel mixture: shape (num_samples, 4)
          - Single-channel clean reference: shape (num_samples,)
          - Sample metadata dictionary
        """
        is_quiet = (noise_meta.get("environment") == "QUIET_INDOOR")

        if snr_db is None:
            if is_quiet:
                # High SNRs (+25 dB to +40 dB) as required for QUIET_INDOOR anchor
                snr_db = float(self.rng.choice([25.0, 28.0, 30.0, 35.0, 40.0]))
            else:
                snr_db = float(self.rng.choice(self.SNR_CANDIDATES))

        if rt60 is None:
            if is_quiet:
                rt60 = float(self.rng.uniform(0.20, 0.38))
            else:
                rt60 = float(self.rng.uniform(0.25, 0.65))

        if noise_angle_deg is None:
            noise_angle_deg = float(self.rng.choice(self.NOISE_ANGLES_DEG))

        cache_key = (round(rt60, 2), round(noise_angle_deg, 1))

        if cache_key in self._rir_cache:
            rirs_speech, rirs_noise = self._rir_cache[cache_key]
        else:
            theta_n_rad = np.radians(noise_angle_deg)
            noise_pos = np.array([
                self.array_center[0] + self.noise_dist * np.cos(theta_n_rad),
                self.array_center[1] + self.noise_dist * np.sin(theta_n_rad),
                self.array_center[2]
            ], dtype=np.float64)

            # Create acoustic room using pyroomacoustics
            e_absorption, max_order = pra.inverse_sabine(rt60, self.room_dim)
            room = pra.ShoeBox(
                self.room_dim,
                fs=self.target_sr,
                materials=pra.Material(e_absorption),
                max_order=min(max_order, 6)
            )
            room.add_microphone_array(self.mic_array_coords)
            room.add_source(self.speech_pos)
            room.add_source(noise_pos)
            room.compute_rir()

            rirs_speech = [room.rir[m][0].copy() for m in range(self.num_mics)]
            rirs_noise = [room.rir[m][1].copy() for m in range(self.num_mics)]
            self._rir_cache[cache_key] = (rirs_speech, rirs_noise)

        # Target length matching inputs
        if target_samples is None:
            target_samples = min(len(speech_audio), len(noise_audio))

        speech_4ch = np.zeros((self.num_mics, target_samples), dtype=np.float32)
        noise_4ch = np.zeros((self.num_mics, target_samples), dtype=np.float32)

        for m in range(self.num_mics):
            rir_speech = rirs_speech[m]
            rir_noise = rirs_noise[m]

            conv_s = signal.fftconvolve(speech_audio, rir_speech, mode='full')[:target_samples]
            conv_n = signal.fftconvolve(noise_audio, rir_noise, mode='full')[:target_samples]

            speech_4ch[m, :len(conv_s)] = conv_s
            noise_4ch[m, :len(conv_n)] = conv_n

        # Calculate active power on reference microphone (Mic 0)
        p_speech = np.mean(speech_4ch[0] ** 2)
        p_noise = np.mean(noise_4ch[0] ** 2)

        if p_noise <= 1e-12:
            scale_factor = 1.0
        else:
            # target_snr = 10 * log10(p_speech / (scale^2 * p_noise))
            target_noise_power = max(p_speech / (10.0 ** (snr_db / 10.0)), 1e-12)
            scale_factor = np.sqrt(target_noise_power / p_noise)

        scaled_noise_4ch = noise_4ch * scale_factor
        mixture_4ch = speech_4ch + scaled_noise_4ch
        clean_ref_1ch = speech_4ch[0].copy()

        # Prevent clipping on export while preserving exact relative calibration
        max_val = np.max(np.abs(mixture_4ch))
        if max_val > 0.95:
            norm = 0.95 / max_val
            mixture_4ch *= norm
            clean_ref_1ch *= norm

        # Interleaved 4-channel output: shape (num_samples, 4)
        mixture_interleaved = mixture_4ch.T

        sample_manifest = {
            "snr_db": snr_db,
            "rt60_seconds": round(rt60, 4),
            "environment": noise_meta.get("environment"),
            "noise_category": noise_meta.get("category"),
            "noise_source_file": noise_meta.get("source_file"),
            "noise_angle_deg": noise_angle_deg,
            "noise_distance_m": self.noise_dist,
            "speech_origin": speech_meta.get("origin"),
            "speaker_id": speech_meta.get("speaker_id"),
            "speaker_gender": speech_meta.get("gender"),
            "speech_source_file": os.path.basename(speech_meta.get("file_path", "")),
            "speech_angle_deg": self.speech_angle_deg,
            "speech_distance_m": self.speech_dist,
            "room_dimensions_m": self.room_dim.tolist(),
            "array_center_m": self.array_center.tolist(),
            "array_radius_m": self.array_radius,
            "num_channels": self.num_mics,
            "sampling_rate": self.target_sr,
            "duration_seconds": round(target_samples / self.target_sr, 3)
        }

        return mixture_interleaved, clean_ref_1ch, sample_manifest
