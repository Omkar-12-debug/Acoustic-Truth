import base64
import io
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import scipy.signal as signal
import soundfile as sf

from src.efm.ledger import SQLiteAuditLedger
from src.pipeline.voice_note_processor import VoiceNoteProcessor


def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in meters between two WGS84 coordinates."""
    r_earth = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))))


class SafetyTriggerEngine:
    """
    Memory-Safe Continuous Circular RAM Buffer & 3-Layer Safety Trigger Engine
    for Mobile Clients (Smartphone Mic -> FastAPI/WebSocket -> BNEM + EFM + SQLite Ledger).

    Key Properties:
      1. Fixed 10.0-second float32 circular ring buffer (~625 KB at 16 kHz); never grows
         and never writes continuous raw audio to disk.
      2. Pre-event lookback slice (default 5.0 s) on trigger activation.
      3. Parallel real-time triggers:
           - Trigger 1: ACOUSTIC_DISTRESS (impulse >= +15 dB above noise floor, >= 80 dBA peak,
             high-prominence siren/alarm spike in 800-3800 Hz, even if VAD == False)
           - Trigger 2: SPEECH_ONSET (VAD False -> True transition triggers instant EFM check)
           - Trigger 3: CONTEXT_SHIFT / PASSIVE_HIGH_NOISE (scene change, >35m GPS jump in noise,
             or > 70 dBA with VAR < 0.05)
           - Trigger 4: MANUAL_SOS (explicit client emergency hook)
      4. Priority Background Noise Enhancement (BNEM) executed on triggered lookback audio
         with transient RAM base64 PCM16 WAV preview (Zero Raw Voice Storage in SQLite).
    """

    def __init__(
        self,
        processor: Optional[VoiceNoteProcessor] = None,
        sample_rate: int = 16000,
        ring_seconds: float = 10.0,
        ledger_path: str = os.path.join("exports", "logs", "audit_ledger.db"),
    ):
        self.sample_rate = sample_rate
        self.ring_seconds = ring_seconds
        self.capacity_samples = int(ring_seconds * sample_rate)  # 160,000 samples (~625 KB)
        self.ledger_path = ledger_path

        self.processor = processor if processor is not None else VoiceNoteProcessor(
            sample_rate=sample_rate, ledger_path=ledger_path
        )

        # Pre-allocated fixed-size circular float32 buffer
        self._ring = np.zeros(self.capacity_samples, dtype=np.float32)
        self._write_idx: int = 0
        self._valid_samples: int = 0
        self._lock = threading.Lock()

        # Streaming detection state
        self.prev_vad_active: bool = False
        self.prev_environment: Optional[str] = None
        self.prev_latitude: Optional[float] = None
        self.prev_longitude: Optional[float] = None
        self._rolling_noise_floor_dbfs: Optional[float] = None

    @property
    def buffer_kb(self) -> float:
        """Exact allocated RAM footprint of the circular audio ring buffer in KiB."""
        return round(float(self._ring.nbytes) / 1024.0, 2)

    @property
    def valid_seconds(self) -> float:
        with self._lock:
            return round(float(self._valid_samples) / self.sample_rate, 2)

    def reset(self) -> None:
        with self._lock:
            self._ring.fill(0.0)
            self._write_idx = 0
            self._valid_samples = 0
            self.prev_vad_active = False
            self.prev_environment = None
            self.prev_latitude = None
            self.prev_longitude = None
            self._rolling_noise_floor_dbfs = None

    def append_audio(self, chunk_16k: np.ndarray) -> None:
        """Overwrites oldest samples in fixed-memory 10.0s circular float32 ring buffer."""
        arr = np.asarray(chunk_16k, dtype=np.float32).reshape(-1)
        n = len(arr)
        if n == 0:
            return

        with self._lock:
            if n >= self.capacity_samples:
                self._ring[:] = arr[-self.capacity_samples:]
                self._write_idx = 0
                self._valid_samples = self.capacity_samples
                return

            end = self._write_idx + n
            if end <= self.capacity_samples:
                self._ring[self._write_idx:end] = arr
            else:
                first_part = self.capacity_samples - self._write_idx
                self._ring[self._write_idx:] = arr[:first_part]
                self._ring[: n - first_part] = arr[first_part:]

            self._write_idx = end % self.capacity_samples
            self._valid_samples = min(self.capacity_samples, self._valid_samples + n)

    def get_lookback_slice(self, seconds: float = 5.0) -> np.ndarray:
        """Extracts up to `seconds` of chronological audio ending at the current write head."""
        req_samples = max(1, int(seconds * self.sample_rate))
        with self._lock:
            count = min(req_samples, self._valid_samples, self.capacity_samples)
            if count == 0:
                return np.zeros(0, dtype=np.float32)

            start = (self._write_idx - count) % self.capacity_samples
            if start < self._write_idx:
                return self._ring[start:self._write_idx].copy()
            return np.concatenate([self._ring[start:], self._ring[:self._write_idx]]).astype(np.float32)

    def _to_16k_mono(self, audio_chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        arr = np.asarray(audio_chunk, dtype=np.float32)
        if arr.ndim > 1:
            if arr.shape[0] <= arr.shape[1]:
                arr = np.mean(arr, axis=0)
            else:
                arr = np.mean(arr, axis=1)
        else:
            arr = arr.reshape(-1)

        if np.issubdtype(audio_chunk.dtype, np.integer):
            arr = arr / float(np.iinfo(audio_chunk.dtype).max)

        if sample_rate != self.sample_rate and len(arr) > 0:
            g = math.gcd(int(sample_rate), self.sample_rate)
            arr = signal.resample_poly(arr, self.sample_rate // g, int(sample_rate) // g).astype(np.float32)

        return np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _encode_b64_wav(audio_mono: np.ndarray, sample_rate: int) -> str:
        buf = io.BytesIO()
        clean = np.clip(
            np.nan_to_num(np.asarray(audio_mono, dtype=np.float32), nan=0.0, posinf=0.99, neginf=-0.99),
            -0.99,
            0.99,
        ).astype(np.float32)
        sf.write(buf, clean, sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _detect_siren_or_alarm_spike(self, chunk: np.ndarray) -> bool:
        """Detects > 14 dB prominence narrowband siren/alarm energy in 800-3800 Hz."""
        if len(chunk) < 256:
            return False
        nperseg = min(1024, len(chunk))
        noverlap = int(0.75 * nperseg)
        f_stft, _, zxx = signal.stft(chunk, fs=self.sample_rate, nperseg=nperseg, noverlap=noverlap)
        psd = np.mean(np.abs(zxx) ** 2, axis=1)
        psd_db = 10.0 * np.log10(psd + 1e-12)
        med_env = signal.medfilt(psd_db, kernel_size=31)
        prominence = psd_db - med_env
        peaks, _ = signal.find_peaks(prominence, height=8.0, distance=6)
        return any(800.0 <= f_stft[p] <= 3800.0 and prominence[p] > 14.0 for p in peaks)

    def _compute_spectral_flux_spike(self, chunk: np.ndarray) -> bool:
        """Detects sharp broadband transient onset flux (e.g. slammed door / crash / scream onset)."""
        if len(chunk) < 512:
            return False
        _, _, zxx = signal.stft(chunk, fs=self.sample_rate, nperseg=256, noverlap=128)
        mag = np.abs(zxx)
        if mag.shape[1] < 3:
            return False
        diff = np.maximum(mag[:, 1:] - mag[:, :-1], 0.0)
        flux = np.sqrt(np.sum(diff ** 2, axis=0))
        med_flux = float(np.median(flux)) + 1e-6
        return bool(np.max(flux) > 6.5 * med_flux and float(np.max(np.abs(chunk))) >= 0.55)

    def process_chunk(
        self,
        audio_chunk: np.ndarray,
        sample_rate: int = 16000,
        user_id: str = "mobile_user",
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        location_accuracy_m: Optional[float] = None,
        force_sos: bool = False,
        ambient_gain_db: float = 12.0,
        speech_suppression: float = 0.85,
        always_enhance_bg: bool = False,
        log_periodic: bool = False,
    ) -> Dict[str, Any]:
        """
        Ingests one mobile audio chunk into the circular RAM ring buffer, runs the 3-layer
        real-time trigger engine, executes BNEM + Path A EFM, and writes metadata to SQLite WAL.
        """
        chunk_16k = self._to_16k_mono(audio_chunk, sample_rate=sample_rate)
        if len(chunk_16k) == 0:
            raise ValueError("Empty audio chunk received.")

        # 1. Raw pre-normalized chunk metrics BEFORE appending or normalizing
        raw_metrics = self.processor.audio_router.compute_raw_energy_metrics(chunk_16k, sample_rate=self.sample_rate)
        raw_peak = raw_metrics["raw_peak"]
        chunk_bg_dbfs = raw_metrics["bg_dbfs"]

        ste, sfm = self.processor.bnem.vad_profiler._compute_ste_and_sfm(chunk_16k)
        max_frame_rms = float(np.sqrt(np.max(ste) + 1e-12))
        peak_spl_db = float(np.clip(20.0 * np.log10(max_frame_rms + 1e-6) + 100.0, 25.0, 100.0))

        # Baseline noise floor tracked prior to potential sudden spike
        prior_floor_dbfs = self._rolling_noise_floor_dbfs if self._rolling_noise_floor_dbfs is not None else chunk_bg_dbfs
        peak_dbfs = float(20.0 * np.log10(max(max_frame_rms, raw_peak * 0.707) + 1e-12))
        jump_over_floor_db = peak_dbfs - prior_floor_dbfs

        # Slow noise-floor tracking update (ignores sudden high-energy bursts)
        if self._rolling_noise_floor_dbfs is None:
            self._rolling_noise_floor_dbfs = chunk_bg_dbfs
        elif chunk_bg_dbfs <= self._rolling_noise_floor_dbfs + 8.0:
            self._rolling_noise_floor_dbfs = 0.7 * self._rolling_noise_floor_dbfs + 0.3 * chunk_bg_dbfs

        # Energy VAD on current chunk (harmonic speech frames well above floor)
        baseline_ste = (10.0 ** (prior_floor_dbfs / 10.0)) + 1e-9
        speech_frames = (ste > max(2e-5, 2.5 * baseline_ste)) & (sfm < 0.36)
        vad_ratio = float(np.mean(speech_frames)) if len(speech_frames) > 0 else 0.0
        vad_active = bool(vad_ratio >= 0.12)

        siren_spike = self._detect_siren_or_alarm_spike(chunk_16k)
        flux_spike = self._compute_spectral_flux_spike(chunk_16k)

        # 2. Append chunk to fixed-size 10.0s circular RAM ring buffer
        self.append_audio(chunk_16k)

        # 3. Extract active window for Path A EFM & acoustics.
        # If the current incoming chunk is already noisy (>= -36 dBFS), classify on the
        # active chunk itself so stale silence from 1-2s ago cannot force a QUIET_INDOOR gate.
        eval_window = self.get_lookback_slice(2.0)
        if raw_metrics["bg_dbfs"] >= -36.0:
            active_raw = chunk_16k
            acoustics = self.processor.compute_acoustics(active_raw)
        else:
            active_raw = eval_window
            acoustics = self.processor.compute_acoustics(eval_window)

        if acoustics["raw_peak"] > 0.08:
            target_pk = float(10.0 ** (-3.0 / 20.0))
            eval_norm = (active_raw / (acoustics["raw_peak"] + 1e-8) * target_pk).astype(np.float32)
        else:
            eval_norm = active_raw

        # Avoid constant zero-padding artifacts when an active noisy chunk is < 2.0s
        win_2s = 2 * self.sample_rate
        if raw_metrics["bg_dbfs"] >= -36.0 and 0 < len(eval_norm) < win_2s:
            reps = (win_2s // len(eval_norm)) + 1
            eval_norm = np.tile(eval_norm, reps)[:win_2s]
            active_raw_for_cls = np.tile(active_raw, reps)[:win_2s]
        else:
            active_raw_for_cls = active_raw

        pred_env, confidence, prob_dict, _ = self.processor.classify_rolling(
            eval_norm, window_sec=2.0, hop_sec=1.0, raw_audio_mono=active_raw_for_cls
        )

        # 4. Evaluate 3 Parallel Triggers (+ Manual SOS)
        # Trigger 1: Acoustic Anomaly & Impulse Spike (fires even if VAD == False,
        # or if siren/sharp impact blast occurs over active speech)
        is_impulse_or_blast = bool(
            (not vad_active and (jump_over_floor_db >= 15.0 or peak_spl_db >= 80.0 or flux_spike))
            or siren_spike
        )
        # Trigger 2: Instant Speech Onset (False -> True transition)
        is_speech_onset = bool((not self.prev_vad_active) and vad_active and not is_impulse_or_blast)

        # Trigger 3: Context-Shift, Rapid GPS Jump (>35m in noise), or Passive High Noise (>70 dBA, VAR < 0.05)
        gps_disp_m = 0.0
        if (
            self.prev_latitude is not None
            and self.prev_longitude is not None
            and latitude is not None
            and longitude is not None
        ):
            gps_disp_m = _haversine_meters(self.prev_latitude, self.prev_longitude, float(latitude), float(longitude))

        is_scene_shift = bool(self.prev_environment is not None and pred_env != self.prev_environment)
        is_gps_noise_jump = bool(gps_disp_m > 35.0 and acoustics["ambient_spl_db"] >= 60.0)
        is_passive_loud = bool(acoustics["ambient_spl_db"] > 70.0 and acoustics["vocal_activity_ratio"] < 0.05)
        is_context_shift = bool(is_scene_shift or is_gps_noise_jump)

        # Update temporal state
        self.prev_vad_active = vad_active
        self.prev_environment = pred_env
        if latitude is not None and longitude is not None:
            self.prev_latitude = float(latitude)
            self.prev_longitude = float(longitude)

        # 5. Priority Trigger Arbitration & Risk Triage
        triggered = False
        trigger_type = "PERIODIC"
        risk_level = "LOW"

        if force_sos:
            triggered = True
            trigger_type = "MANUAL_SOS"
            risk_level = "HIGH"
        elif is_impulse_or_blast:
            triggered = True
            trigger_type = "ACOUSTIC_DISTRESS"
            risk_level = "HIGH"
        elif is_speech_onset:
            triggered = True
            trigger_type = "SPEECH_ONSET"
            risk_level = "MEDIUM" if (pred_env in ("STREET", "TRANSIT") or is_context_shift) else "LOW"
        elif is_context_shift or is_passive_loud:
            triggered = True
            trigger_type = "CONTEXT_SHIFT" if is_context_shift else "PASSIVE_HIGH_NOISE"
            risk_level = "MEDIUM"

        # 6. Execute Priority BNEM on triggered lookback slice (or live preview)
        enhanced_bg_wav_b64: Optional[str] = None
        raw_snippet_wav_b64: Optional[str] = None
        bnem_telemetry: Optional[Dict[str, Any]] = None

        if triggered or always_enhance_bg:
            lookback_sec = 5.0 if trigger_type in ("ACOUSTIC_DISTRESS", "MANUAL_SOS") else 2.5
            lookback_audio = self.get_lookback_slice(lookback_sec)
            if len(lookback_audio) > 0:
                enhanced_bg, bnem_telemetry = self.processor.bnem.enhance_background(
                    lookback_audio,
                    ambient_gain_db=ambient_gain_db,
                    speech_suppression=speech_suppression,
                )
                enhanced_bg_wav_b64 = self._encode_b64_wav(enhanced_bg, self.sample_rate)
                raw_snippet_wav_b64 = self._encode_b64_wav(lookback_audio, self.sample_rate)

        # 7. Log Zero-Voice Metadata + GPS + Trigger into SQLite WAL Ledger
        ledger_entry_id: Optional[int] = None
        hmac_signature: Optional[str] = None
        if triggered or log_periodic:
            ledger = SQLiteAuditLedger(db_path=self.ledger_path)
            status_flag = f"SAFETY_{trigger_type}_{risk_level}"
            record = ledger.create_record(
                user_id=user_id,
                environment=pred_env,
                confidence=round(confidence, 3),
                ambient_spl_db=acoustics["ambient_spl_db"],
                snr_db=acoustics["snr_db"],
                vocal_activity_ratio=acoustics["vocal_activity_ratio"],
                latitude=latitude,
                longitude=longitude,
                location_accuracy_m=location_accuracy_m,
                trigger_type=trigger_type,
                risk_level=risk_level,
                status_flag=status_flag,
            )
            ledger_entry_id = record.get("id")
            hmac_signature = record.get("hmac_signature")

        return {
            "triggered": triggered,
            "trigger_type": trigger_type,
            "risk_level": risk_level,
            "environment": pred_env,
            "confidence": round(float(confidence), 3),
            "class_probabilities": prob_dict,
            "vad_active": vad_active,
            "ambient_spl_db": acoustics["ambient_spl_db"],
            "peak_spl_db": round(peak_spl_db, 1),
            "snr_db": acoustics["snr_db"],
            "vocal_activity_ratio": acoustics["vocal_activity_ratio"],
            "latitude": round(float(latitude), 6) if latitude is not None else None,
            "longitude": round(float(longitude), 6) if longitude is not None else None,
            "location_accuracy_m": round(float(location_accuracy_m), 2) if location_accuracy_m is not None else None,
            "gps_displacement_m": round(gps_disp_m, 2),
            "ledger_entry_id": ledger_entry_id,
            "hmac_signature": hmac_signature,
            "buffer_kb": self.buffer_kb,
            "buffer_valid_seconds": self.valid_seconds,
            "bnem_telemetry": bnem_telemetry,
            "enhanced_background_wav_b64": enhanced_bg_wav_b64,
            "raw_snippet_wav_b64": raw_snippet_wav_b64,
        }
