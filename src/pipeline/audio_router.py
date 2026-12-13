import numpy as np
from typing import Dict, Any


class DynamicAudioRouter:
    """
    Hardware-Agnostic Audio Ingestion Router for Sanatan Kalki - Acoustic Truth.
    Dynamically detects channel topology from audio tensor shape and routes to the
    appropriate processing pipeline:
      - MONO (1-ch):  Bypass MVDR beamforming. Route directly to causal DC-CRN.
      - STEREO (2-ch): Average both channels to mono. Bypass beamforming.
      - MULTI_CHANNEL (3+ ch): Activate spatial MVDR beamforming.
    """

    CHANNEL_THRESHOLD_BEAMFORM = 2  # Channels >= 2 trigger beamforming

    @staticmethod
    def compute_raw_energy_metrics(
        audio_raw: np.ndarray,
        sample_rate: int = 16000
    ) -> Dict[str, float]:
        """
        Measures pre-normalized raw signal energy and speech-independent noise floor:
          - raw_rms: Full-buffer RMS amplitude before any gain scaling
          - raw_peak: Full-buffer peak amplitude before any gain scaling
          - bg_rms: 20th-percentile RMS across 25 ms frames (10 ms hop)
          - bg_dbfs: 20 * log10(bg_rms)
          - ambient_spl_db: Calibrated ambient SPL (dBA) clipped to [25.0, 100.0]
        """
        arr = np.asarray(audio_raw, dtype=np.float32)
        if arr.ndim > 1:
            if arr.shape[0] <= arr.shape[1]:
                arr = np.mean(arr, axis=0)
            else:
                arr = np.mean(arr, axis=1)

        if len(arr) == 0:
            return {
                "raw_rms": 0.0,
                "raw_peak": 0.0,
                "bg_rms": 0.0,
                "bg_dbfs": -120.0,
                "ambient_spl_db": 25.0,
            }

        raw_rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
        raw_peak = float(np.max(np.abs(arr)))

        frame_len = max(1, int(0.025 * sample_rate))  # 25 ms
        hop_len = max(1, int(0.010 * sample_rate))    # 10 ms
        if len(arr) < frame_len:
            frame_rms = np.array([raw_rms], dtype=np.float32)
        else:
            num_frames = (len(arr) - frame_len) // hop_len + 1
            frame_rms = np.array(
                [
                    np.sqrt(np.mean(arr[i * hop_len: i * hop_len + frame_len] ** 2) + 1e-12)
                    for i in range(num_frames)
                ],
                dtype=np.float32,
            )

        bg_rms = float(np.percentile(frame_rms, 20))
        bg_dbfs = float(20.0 * np.log10(bg_rms + 1e-12))
        ambient_spl_db = float(np.clip(20.0 * np.log10(bg_rms + 1e-6) + 100.0, 25.0, 100.0))

        return {
            "raw_rms": raw_rms,
            "raw_peak": raw_peak,
            "bg_rms": bg_rms,
            "bg_dbfs": round(bg_dbfs, 2),
            "ambient_spl_db": round(ambient_spl_db, 1),
        }

    def ingest(self, audio_tensor: np.ndarray) -> Dict[str, Any]:
        """
        Reads audio_tensor.shape and returns a routing dict with:
          - mode: "MONO" | "STEREO" | "MULTI_CHANNEL"
          - beamform: bool (False if 1 channel, True if >= 2 channels)
          - audio_mono: np.ndarray (1D mono signal)
          - audio_multichannel: np.ndarray or None (original multichannel if applicable)
        """
        audio_tensor = np.asarray(audio_tensor, dtype=np.float32)

        # 1D array: pure mono
        if audio_tensor.ndim == 1:
            return {
                "mode": "MONO",
                "beamform": False,
                "audio_mono": audio_tensor,
                "audio_multichannel": None
            }

        # 2D array: determine channel axis (shorter dimension is channels)
        if audio_tensor.ndim == 2:
            # Convention: (samples, channels) or (channels, samples)
            # The shorter dimension is channels
            if audio_tensor.shape[0] <= audio_tensor.shape[1]:
                # Shape is (channels, samples) — transpose to (samples, channels)
                channels = audio_tensor.shape[0]
                audio_2d = audio_tensor.T  # -> (samples, channels)
            else:
                # Shape is (samples, channels)
                channels = audio_tensor.shape[1]
                audio_2d = audio_tensor

            if channels == 1:
                return {
                    "mode": "MONO",
                    "beamform": False,
                    "audio_mono": audio_2d[:, 0].flatten(),
                    "audio_multichannel": None
                }
            elif channels == 2:
                # Dual-mic earpods (channels >= 2): activate spatial beamforming
                audio_mono = np.mean(audio_2d, axis=1).astype(np.float32)
                return {
                    "mode": "STEREO",
                    "beamform": True,
                    "audio_mono": audio_mono,
                    "audio_multichannel": audio_2d
                }
            else:
                # 3+ channels (e.g. ReSpeaker 4-mic): activate spatial MVDR beamforming
                audio_mono = audio_2d[:, 0].astype(np.float32)
                return {
                    "mode": "MULTI_CHANNEL",
                    "beamform": True,
                    "audio_mono": audio_mono,
                    "audio_multichannel": audio_2d
                }

        # Fallback for unexpected dimensions: flatten to mono
        return {
            "mode": "MONO",
            "beamform": False,
            "audio_mono": audio_tensor.flatten().astype(np.float32),
            "audio_multichannel": None
        }
