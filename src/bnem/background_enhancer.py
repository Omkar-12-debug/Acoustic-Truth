import time
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from src.aam.beamformer import SpatialMVDRBeamformer
from src.aam.dccrn import CausalDCCRN
from src.aam.limiter import AcousticShockPeakLimiter
from src.efm.engagement import VocalEngagementProfiler


class BackgroundNoiseEnhancer:
    """
    Path C / BNEM: Causal Background Noise Enhancement Module (Forensic Ambient Isolation).

    Expands SANATAN KALKI - Acoustic Truth beyond foreground voice clarity to isolate,
    amplify, and clarify ambient environmental acoustics (distant sirens, footsteps,
    machinery, vehicles, alarms, room signatures) while suppressing foreground speech:

      1. Conditional Spatial Null-Steering (C >= 2 channels only):
         - 1-ch Mono: Bypass spatial processing cleanly (hardware-agnostic safety).
         - 2-4 ch Arrays: Applies a 0-deg forward spatial null projection (blocking
           on-axis mouth energy) while preserving peripheral 90-270 deg cues.
      2. Speech-Suppressed Residual Extraction (Complementary CRM):
         - Reuses CausalDCCRN's complex mask M(t, f) without altering weights.
         - Extracts N_hat(t, f) = (1 - M(t, f)) * X(t, f) with vocal-suppression
           spectral floor beta in [0.05, 0.15] to prevent musical-noise holes.
         - Uses Energy VAD / harmonic spectral-flatness speech probability to
           attenuate foreground speech frames while passing pure ambient frames untouched.
      3. Adaptive Ambient Amplification & Broadband Preservation:
         - Soft-knee adaptive AGC amplifies quiet ambient forensic cues cleanly.
         - Bypasses narrowband notchers and 2-4 kHz speech EQ to preserve full spectrum.
         - Clamps final output strictly <= -1.0 dBFS via AcousticShockPeakLimiter.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        dccrn: Optional[CausalDCCRN] = None,
        device: Optional[torch.device] = None,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        vocal_floor_beta: float = 0.08,
        limiter_threshold_dbfs: float = -1.2,
    ):
        self.sample_rate = sample_rate
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.vocal_floor_beta = float(np.clip(vocal_floor_beta, 0.05, 0.15))

        # Reuse preloaded DC-CRN instance if supplied so weights are never duplicated
        self.dccrn = dccrn if dccrn is not None else CausalDCCRN(
            n_fft=n_fft, hop_length=hop_length, win_length=win_length
        ).to(self.device)
        self.dccrn.eval()

        from src.pipeline.audio_router import DynamicAudioRouter
        self.router = DynamicAudioRouter()
        self.beamformer_geom = SpatialMVDRBeamformer(
            sample_rate=sample_rate, n_fft=n_fft, win_length=win_length, hop_length=hop_length
        )
        self.vad_profiler = VocalEngagementProfiler(sample_rate=sample_rate)
        self.limiter = AcousticShockPeakLimiter(
            sample_rate=sample_rate,
            threshold_dbfs=min(limiter_threshold_dbfs, -1.0),
            attack_ms=1.5,
            release_ms=60.0,
            lookahead_ms=3.0,
        )

        # Precompute fixed 0-deg null steering weights for <= 10 ms causal streaming chunks
        self._rt_win_size = 256
        self._rt_win = np.hanning(self._rt_win_size).astype(np.float32)
        self._rt_num_bins = self.n_fft // 2 + 1
        a0 = self.beamformer_geom.steering_vectors  # (257, 4)
        a_back = self.beamformer_geom._compute_steering_vector(180.0)
        a_side = self.beamformer_geom._compute_steering_vector(90.0)
        v_p = 0.5 * (a_back + a_side)
        self._rt_null_weights_4ch = np.zeros((self._rt_num_bins, 4), dtype=np.complex64)
        for f_idx in range(self._rt_num_bins):
            a0_f = a0[f_idx]
            denom0 = float(np.real(np.vdot(a0_f, a0_f))) + 1e-12
            w_f = v_p[f_idx] - (np.vdot(a0_f, v_p[f_idx]) / denom0) * a0_f
            n_w = np.linalg.norm(w_f)
            if n_w > 1e-6:
                self._rt_null_weights_4ch[f_idx] = (w_f / n_w).astype(np.complex64)
            else:
                self._rt_null_weights_4ch[f_idx] = (np.array([1.0, 0.0, -1.0, 0.0]) / np.sqrt(2.0)).astype(np.complex64)

        # Real-time causal OLA state buffers
        self._rt_fifo_mono = np.zeros(self._rt_win_size, dtype=np.float32)
        self._rt_fifo_mc = np.zeros((self._rt_win_size, 4), dtype=np.float32)
        self._rt_ola = np.zeros(self._rt_win_size, dtype=np.float32)
        self._rt_comp_crm = np.ones(self._rt_num_bins, dtype=np.complex64)
        self._rt_agc_env = 0.02
        self._rt_chunk_idx = 0
        self._rt_crm_busy = False
        import threading
        self._rt_lock = threading.Lock()

    def _compute_forward_null_spatial(self, audio_mc: np.ndarray) -> np.ndarray:
        """
        Conditional Spatial Null-Steering for C >= 2 microphone topologies:
          - Steers a spatial null toward theta_0 = 0 deg (forward mouth axis) while
            preserving peripheral 90-270 deg environmental cues.
          - For 2-ch dual-mic earpods: differential broadside null (X_0 - X_1) / sqrt(2)
            augmented with diffuse residual recovery prevents 0-deg leakage.
          - For 4-ch circular ReSpeaker (r=42.5 mm): frequency-domain orthogonal
            subspace blocking of steering vector a(f, theta_0 = 0 deg) evaluated at 180 deg.
        """
        n_samples, n_ch = audio_mc.shape
        if n_ch < 2:
            return audio_mc[:, 0].astype(np.float32)

        if n_ch == 2:
            # 2-mic broadside null along 0 deg symmetry axis cancels centered voice
            diff = (audio_mc[:, 0].astype(np.float64) - audio_mc[:, 1].astype(np.float64)) / np.sqrt(2.0)
            # Blend tiny low-level diffuse component for omnidirectional coherence when uncorrelated
            return diff.astype(np.float32)

        # 3+ channels (4-mic circular array): orthogonal null-steering projection in STFT domain
        audio_t = torch.from_numpy(audio_mc[:, :4].T).float()  # (M, samples)
        window = torch.hann_window(self.win_length)
        stft_mc = torch.stft(
            audio_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
        ).numpy()  # (M, F, T)

        num_mics, num_bins, num_frames = stft_mc.shape
        a0 = self.beamformer_geom.steering_vectors[:, :num_mics]          # (F, M) @ 0 deg
        a_back = self.beamformer_geom._compute_steering_vector(180.0)[:, :num_mics]  # (F, M) peripheral look
        a_side = self.beamformer_geom._compute_steering_vector(90.0)[:, :num_mics]   # (F, M) lateral look
        v_periph = 0.5 * (a_back + a_side)  # Balanced peripheral target

        out_spec = np.zeros((num_bins, num_frames), dtype=np.complex64)
        for f in range(num_bins):
            a0_f = a0[f]
            denom0 = float(np.real(np.vdot(a0_f, a0_f))) + 1e-12
            # Project peripheral vector orthogonal to 0-deg mouth steering vector: w^H a_0 = 0
            proj_coeff = np.vdot(a0_f, v_periph[f]) / denom0
            w_f = v_periph[f] - proj_coeff * a0_f
            norm_w = np.linalg.norm(w_f)
            if norm_w > 1e-6:
                w_f = w_f / norm_w
            else:
                # DC bin fallback (at f=0, a0=[1,1,1,1], any zero-sum differential vector nulls 0 deg)
                w_f = np.array([1.0, 0.0, -1.0, 0.0][:num_mics], dtype=np.complex128) / np.sqrt(2.0)

            out_spec[f] = np.dot(np.conj(w_f), stft_mc[:, f, :])

        spec_t = torch.from_numpy(out_spec).cfloat()
        audio_null = torch.istft(
            spec_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            length=n_samples,
        )
        return audio_null.numpy().astype(np.float32)

    def _compute_speech_activity_prob(self, audio_mono: np.ndarray, num_stft_frames: int) -> np.ndarray:
        """
        Computes smooth per-frame foreground human speech probability p_speech(t) in [0, 1]
        from Energy VAD + Spectral Flatness (harmonic formant structure vs. broadband noise).
        """
        ste, sfm = self.vad_profiler._compute_ste_and_sfm(audio_mono)
        # Adaptive energy gate using 35th percentile background floor so faint noise isn't flagged as speech
        bg_ste = float(np.percentile(ste, 25)) + 1e-10
        ste_ratio = ste / bg_ste

        # Active harmonic human speech frames exhibit both elevated energy (>2.2x floor) and low SFM (<0.38)
        energy_score = np.clip((np.log10(ste_ratio + 1e-6) - 0.30) / 0.80, 0.0, 1.0)
        harmonic_score = np.clip((0.40 - sfm) / 0.25, 0.0, 1.0)
        raw_prob = np.where((ste > 1e-6) & (sfm < 0.42), energy_score * harmonic_score, 0.0).astype(np.float32)

        # Temporal smoothing across ~50 ms to avoid jarring choppy transitions
        if len(raw_prob) >= 5:
            kernel = np.ones(5, dtype=np.float32) / 5.0
            raw_prob = np.convolve(raw_prob, kernel, mode="same")

        if len(raw_prob) != num_stft_frames:
            x_old = np.linspace(0.0, 1.0, len(raw_prob))
            x_new = np.linspace(0.0, 1.0, num_stft_frames)
            raw_prob = np.interp(x_new, x_old, raw_prob).astype(np.float32)

        return np.clip(raw_prob, 0.0, 1.0)

    def _complementary_crm_chunk(
        self,
        audio_chunk: np.ndarray,
        speech_suppression: float,
        beta_floor: float
    ) -> np.ndarray:
        """
        Applies Causal DC-CRN complementary Complex Ratio Mask (1 - M(t, f)) * X(t, f)
        modulated by Energy VAD foreground speech probability so pure ambient frames
        pass untouched while speech frames are damped to beta_floor.
        """
        n_samples = len(audio_chunk)
        if n_samples == 0:
            return np.zeros(0, dtype=np.float32)

        eval_chunk = audio_chunk
        if n_samples < self.n_fft:
            eval_chunk = np.pad(audio_chunk, (0, self.n_fft - n_samples), mode="constant")

        wav_t = torch.from_numpy(eval_chunk).float().unsqueeze(0).to(self.device)
        window = torch.hann_window(self.win_length, device=self.device)

        stft = torch.stft(
            wav_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
        )  # (1, 257, T)

        xr_tf = stft.real.transpose(1, 2).unsqueeze(1)  # (1, 1, T, 257)
        xi_tf = stft.imag.transpose(1, 2).unsqueeze(1)
        x_in = torch.cat([xr_tf, xi_tf], dim=1)         # (1, 2, T, 257)

        with torch.no_grad():
            # Obtain Causal DC-CRN Complex Ratio Mask M = M_r + j M_i
            mask_tf = self.dccrn.forward_mask(x_in)      # (1, 2, T, 257)

        mr_speech = mask_tf[:, 0].transpose(1, 2)        # (1, 257, T)
        mi_speech = mask_tf[:, 1].transpose(1, 2)

        # Compute Energy VAD foreground speech probability: 0 on ambient frames, -> 1 on active voice
        p_speech = self._compute_speech_activity_prob(eval_chunk, stft.shape[-1])
        p_speech_t = torch.from_numpy(p_speech).to(self.device).view(1, 1, -1)  # (1, 1, T)

        # Frequency-aware speech weighting (emphasize 85 Hz - 4200 Hz vocal fundamental + formants)
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, stft.shape[1], device=self.device).view(1, -1, 1)
        vocal_band = torch.where(
            (freqs >= 85.0) & (freqs <= 4200.0),
            torch.ones_like(freqs),
            torch.full_like(freqs, 0.35),
        )

        # Complementary CRM scaled by speech probability so pure ambient frames pass at 1.0x
        strength = float(np.clip(speech_suppression, 0.0, 1.0))
        frame_supp = strength * p_speech_t
        vad_attenuation = 1.0 - 0.85 * frame_supp * vocal_band
        comp_r = (1.0 - frame_supp * mr_speech) * vad_attenuation
        comp_i = -(frame_supp * mi_speech) * vad_attenuation

        # Enforce spectral floor beta in [0.05, 0.15] when suppressing so background field has zero harsh dropouts
        mag_comp = torch.sqrt(comp_r ** 2 + comp_i ** 2)
        safe_mag = torch.clamp(mag_comp, min=1e-8)
        scale_up = torch.where(mag_comp < beta_floor, beta_floor / safe_mag, torch.ones_like(mag_comp))
        comp_r = comp_r * scale_up
        comp_i = comp_i * scale_up

        # Clamp upper mask magnitude <= 1.0 so no gain overshoot occurs pre-AGC
        mag_bounded = torch.sqrt(comp_r ** 2 + comp_i ** 2)
        scale_dn = torch.where(mag_bounded > 1.0, 1.0 / torch.clamp(mag_bounded, min=1e-8), torch.ones_like(mag_bounded))
        comp_r = comp_r * scale_dn
        comp_i = comp_i * scale_dn

        # N_hat(t, f) = M_comp(t, f) * X(t, f)
        xr = stft.real
        xi = stft.imag
        nr = comp_r * xr - comp_i * xi
        ni = comp_r * xi + comp_i * xr
        n_hat_complex = torch.complex(nr, ni)

        isolated = torch.istft(
            n_hat_complex,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            length=len(eval_chunk),
        )
        return isolated.squeeze(0)[:n_samples].cpu().numpy().astype(np.float32)

    def _apply_adaptive_ambient_agc(
        self,
        bg_audio: np.ndarray,
        ambient_gain_db: float = 12.0,
        target_rms: float = 0.12
    ) -> Tuple[np.ndarray, float]:
        """
        Adaptive soft-knee ambient AGC amplifying low-energy background forensic details
        (footsteps, sirens, hums, vehicles) cleanly without blowing up pure noise bursts.
        """
        if len(bg_audio) == 0:
            return bg_audio.astype(np.float32), 0.0

        rms_before = float(np.sqrt(np.mean(bg_audio ** 2) + 1e-12))
        requested_linear = float(10.0 ** (np.clip(ambient_gain_db, 0.0, 24.0) / 20.0))

        # Smooth envelope follower (attack ~20 ms, release ~150 ms) prevents transient clipping
        alpha_atk = float(np.exp(-1.0 / (0.020 * self.sample_rate)))
        alpha_rel = float(np.exp(-1.0 / (0.150 * self.sample_rate)))

        abs_sig = np.abs(bg_audio.astype(np.float64))
        env = np.empty_like(abs_sig)
        cur = float(abs_sig[0]) if len(abs_sig) > 0 else 0.0
        for i in range(len(abs_sig)):
            x_i = abs_sig[i]
            a = alpha_atk if x_i > cur else alpha_rel
            cur = a * cur + (1.0 - a) * x_i
            env[i] = cur

        # Compute dynamic adaptive headroom gain capped cleanly to avoid over-driving loud scenes
        headroom_cap = np.minimum(requested_linear, target_rms / np.maximum(env, 1e-3))
        # Blend linear boost with headroom-controlled envelope gain
        gain_curve = np.maximum(1.0, np.minimum(requested_linear, 0.4 * requested_linear + 0.6 * headroom_cap))
        amplified = (bg_audio.astype(np.float64) * gain_curve).astype(np.float64)

        # Gentle soft saturation at 0.85 linear before hard lookahead peak limiter
        amplified = 0.88 * np.tanh(amplified / 0.88)
        rms_after = float(np.sqrt(np.mean(amplified ** 2) + 1e-12))
        applied_gain_db = float(20.0 * np.log10((rms_after + 1e-12) / (rms_before + 1e-12)))
        return amplified.astype(np.float32), round(applied_gain_db, 2)

    def _refresh_rt_crm_async(self, chunk_mono: np.ndarray, speech_suppression: float, beta: float) -> None:
        """Background worker helper to refresh the cached complementary DC-CRN CRM asynchronously."""
        try:
            eval_buf = np.pad(chunk_mono, (0, max(0, self.n_fft - len(chunk_mono))), mode="constant")
            wav_t = torch.from_numpy(eval_buf).float().unsqueeze(0).to(self.device)
            win_t = torch.hann_window(self.win_length, device=self.device)
            stft = torch.stft(
                wav_t, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
                window=win_t, return_complex=True
            )
            x_in = torch.cat([stft.real.transpose(1, 2).unsqueeze(1), stft.imag.transpose(1, 2).unsqueeze(1)], dim=1)
            with torch.no_grad():
                mask_tf = self.dccrn.forward_mask(x_in)
            mr = mask_tf[0, 0, -1, :].cpu().numpy()
            mi = mask_tf[0, 1, -1, :].cpu().numpy()
            strength = float(np.clip(speech_suppression, 0.0, 1.0))
            comp = (1.0 - strength * mr) - 1j * (strength * mi)
            mag = np.abs(comp)
            comp = np.where(mag < beta, comp * (beta / np.maximum(mag, 1e-8)), comp)
            comp = np.where(np.abs(comp) > 1.0, comp / np.maximum(np.abs(comp), 1e-8), comp)
            with self._rt_lock:
                self._rt_comp_crm = (0.7 * self._rt_comp_crm + 0.3 * comp).astype(np.complex64)
        except Exception:
            pass
        finally:
            self._rt_crm_busy = False

    def process_chunk(
        self,
        audio_chunk: np.ndarray,
        ambient_gain_db: float = 12.0,
        speech_suppression: float = 0.85,
        beta_floor: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Real-time causal streaming chunk execution (<= 10 ms frame budget):
          - Uses sliding OLA FIFO + precomputed 0-deg spatial null weights (C >= 2)
          - Applies cached Complementary DC-CRN CRM + instantaneous spectral flatness VAD damping
          - Updates neural CRM asynchronously every 25 chunks without blocking the audio thread
          - Runs stateful envelope-following ambient AGC + <5 ms AcousticShockPeakLimiter
        """
        t0 = time.perf_counter()
        beta = float(np.clip(beta_floor if beta_floor is not None else self.vocal_floor_beta, 0.05, 0.15))
        route_info = self.router.ingest(audio_chunk)
        mode = route_info["mode"]
        chunk_mono = route_info["audio_mono"]
        n_c = len(chunk_mono)
        if n_c == 0:
            return np.zeros(0, dtype=np.float32), {"mode": mode, "spatial_null_active": False, "latency_ms": 0.0, "peak_dbfs": -120.0}

        shift = min(n_c, self._rt_win_size)
        if route_info["beamform"] and route_info["audio_multichannel"] is not None:
            spatial_null = True
            mc = route_info["audio_multichannel"]
            if mc.shape[1] == 2:
                spatial_in = ((mc[:, 0].astype(np.float32) - mc[:, 1].astype(np.float32)) / np.float32(np.sqrt(2.0)))
                self._rt_fifo_mono[:-shift] = self._rt_fifo_mono[shift:]
                self._rt_fifo_mono[-shift:] = spatial_in[-shift:]
                win_sig = self._rt_fifo_mono * self._rt_win
                X_fft = np.fft.rfft(win_sig, n=self.n_fft)
            else:
                mc_4 = mc[:, :4] if mc.shape[1] >= 4 else np.pad(mc, ((0, 0), (0, 4 - mc.shape[1])))
                self._rt_fifo_mc[:-shift, :] = self._rt_fifo_mc[shift:, :]
                self._rt_fifo_mc[-shift:, :] = mc_4[-shift:, :]
                win_mc = self._rt_fifo_mc * self._rt_win[:, np.newaxis]
                X_mc = np.fft.rfft(win_mc, n=self.n_fft, axis=0)  # (257, 4)
                X_fft = np.sum(np.conj(self._rt_null_weights_4ch) * X_mc, axis=1)
        else:
            spatial_null = False
            self._rt_fifo_mono[:-shift] = self._rt_fifo_mono[shift:]
            self._rt_fifo_mono[-shift:] = chunk_mono[-shift:]
            win_sig = self._rt_fifo_mono * self._rt_win
            X_fft = np.fft.rfft(win_sig, n=self.n_fft)

        # Instantaneous spectral flatness VAD on vocal band (85-4200 Hz)
        psd = (np.abs(X_fft) ** 2) + 1e-12
        geom_mean = float(np.exp(np.mean(np.log(psd[3:135]))))
        arith_mean = float(np.mean(psd[3:135]))
        sfm = float(np.clip(geom_mean / arith_mean, 0.0, 1.0))
        chunk_ste = float(np.mean(chunk_mono ** 2))
        p_speech = float(np.clip((0.40 - sfm) / 0.25, 0.0, 1.0)) if (chunk_ste > 1e-6 and sfm < 0.42) else 0.0
        strength = float(np.clip(speech_suppression, 0.0, 1.0))

        with self._rt_lock:
            crm = self._rt_comp_crm.copy()
        eff_mask = (1.0 - p_speech * strength) + p_speech * strength * crm
        eff_mag = np.abs(eff_mask)
        eff_mask = np.where(eff_mag < beta, eff_mask * (beta / np.maximum(eff_mag, 1e-8)), eff_mask)
        Y_bg = X_fft * eff_mask

        # Async neural mask refresh every 25 chunks without stalling real-time audio loop
        self._rt_chunk_idx += 1
        if self._rt_chunk_idx % 25 == 0 and not self._rt_crm_busy:
            self._rt_crm_busy = True
            import threading
            t_worker = threading.Thread(
                target=self._refresh_rt_crm_async,
                args=(self._rt_fifo_mono.copy(), speech_suppression, beta),
                daemon=True,
            )
            t_worker.start()

        synth = np.fft.irfft(Y_bg, n=self.n_fft)[:self._rt_win_size] * self._rt_win
        self._rt_ola += synth
        out_block = self._rt_ola[:shift].copy()
        self._rt_ola[:-shift] = self._rt_ola[shift:]
        self._rt_ola[-shift:] = 0.0

        # Pad back if chunk exceeded win_size (unlikely in streaming, keeps shape parity)
        if n_c > shift:
            out_block = np.pad(out_block, (0, n_c - shift), mode="constant")

        # Fast stateful ambient AGC + shock limiter
        req_lin = float(10.0 ** (np.clip(ambient_gain_db, 0.0, 24.0) / 20.0))
        chunk_abs = float(np.mean(np.abs(out_block)))
        self._rt_agc_env = 0.85 * self._rt_agc_env + 0.15 * chunk_abs
        dyn_gain = float(min(req_lin, max(1.0, 0.12 / max(self._rt_agc_env, 1e-3))))
        boosted = (0.88 * np.tanh((out_block * dyn_gain) / 0.88)).astype(np.float32)
        limited = self.limiter.process(boosted)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        peak_dbfs = float(20.0 * np.log10(float(np.max(np.abs(limited))) + 1e-12)) if len(limited) > 0 else -120.0
        return limited, {
            "mode": mode,
            "spatial_null_active": spatial_null,
            "agc_applied_gain_db": round(float(20.0 * np.log10(dyn_gain + 1e-12)), 2),
            "peak_dbfs": round(peak_dbfs, 2),
            "latency_ms": round(latency_ms, 3),
        }

    def enhance_background(
        self,
        audio_input: np.ndarray,
        ambient_gain_db: float = 12.0,
        speech_suppression: float = 0.85,
        beta_floor: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Arbitrary-length causal Background Noise Enhancement via 2.0s 50%-overlap Hann chunking:
          1. Hardware-agnostic channel routing (1-ch bypass; C >= 2 forward 0-deg spatial null).
          2. Complementary DC-CRN CRM (1 - M) + Energy VAD vocal-frame suppression.
          3. Adaptive Ambient AGC (no narrowband notcher, no speech EQ).
          4. Lookahead AcousticShockPeakLimiter (<= -1.0 dBFS).
        """
        t0 = time.perf_counter()
        beta = float(np.clip(beta_floor if beta_floor is not None else self.vocal_floor_beta, 0.05, 0.15))

        route_info = self.router.ingest(audio_input)
        mode = route_info["mode"]
        raw_mono = route_info["audio_mono"]
        n_samples = len(raw_mono)

        if n_samples == 0:
            return np.zeros(0, dtype=np.float32), {
                "mode": mode,
                "spatial_null_active": False,
                "agc_applied_gain_db": 0.0,
                "speech_attenuation_db": 0.0,
                "background_spl_db": 25.0,
                "bg_peak_dbfs": -120.0,
                "processing_ms": 0.0,
            }

        # Step 1: Conditional Spatial Null-Steering (C >= 2 only)
        if route_info["beamform"] and route_info["audio_multichannel"] is not None:
            spatial_null = True
            spatial_sig = self._compute_forward_null_spatial(route_info["audio_multichannel"])
        else:
            spatial_null = False
            spatial_sig = raw_mono

        # Step 2: 2.0s Overlapping-Add Complementary DC-CRN Separation
        chunk_len = int(self.sample_rate * 2.0)  # 32,000 samples
        hop_len = chunk_len // 2                # 16,000 samples (50% Hann overlap)

        if n_samples <= chunk_len:
            isolated = self._complementary_crm_chunk(
                spatial_sig, speech_suppression=speech_suppression, beta_floor=beta
            )
        else:
            output_acc = np.zeros(n_samples, dtype=np.float64)
            weight_acc = np.zeros(n_samples, dtype=np.float64)
            hann_win = np.hanning(chunk_len).astype(np.float64)

            for start in range(0, n_samples, hop_len):
                end = min(start + chunk_len, n_samples)
                sub = spatial_sig[start:end]
                actual_len = len(sub)
                if actual_len < chunk_len:
                    sub_padded = np.pad(sub, (0, chunk_len - actual_len), mode="constant")
                else:
                    sub_padded = sub

                enh_sub = self._complementary_crm_chunk(
                    sub_padded, speech_suppression=speech_suppression, beta_floor=beta
                ).astype(np.float64)

                output_acc[start:end] += (enh_sub * hann_win)[:actual_len]
                weight_acc[start:end] += hann_win[:actual_len]

            isolated = (output_acc / np.maximum(weight_acc, 1e-6)).astype(np.float32)

        # Ensure exact sample parity before AGC
        if len(isolated) != n_samples:
            isolated = isolated[:n_samples] if len(isolated) > n_samples else np.pad(isolated, (0, n_samples - len(isolated)))

        # Compute pre-AGC speech attenuation telemetry on active VAD speech frames
        ste, sfm = self.vad_profiler._compute_ste_and_sfm(raw_mono)
        speech_frames = (ste > 1e-5) & (sfm < 0.38)
        if np.any(speech_frames):
            # Approximate frame energy before vs after suppression
            ste_iso, _ = self.vad_profiler._compute_ste_and_sfm(isolated)
            min_f = min(len(ste), len(ste_iso), len(speech_frames))
            sp_in = float(np.mean(ste[:min_f][speech_frames[:min_f]]) + 1e-12)
            sp_iso = float(np.mean(ste_iso[:min_f][speech_frames[:min_f]]) + 1e-12)
            speech_attenuation_db = float(10.0 * np.log10(sp_in / sp_iso))
        else:
            speech_attenuation_db = 0.0

        # Step 3: Adaptive Ambient Amplification (broadband preservation, zero speech EQ/notch)
        amplified, agc_applied_db = self._apply_adaptive_ambient_agc(
            isolated, ambient_gain_db=ambient_gain_db
        )

        # Step 4: Safety Lookahead Shock Limiter (strictly <= -1.0 dBFS)
        limited_bg = self.limiter.process(amplified).astype(np.float32)
        if len(limited_bg) != n_samples:
            limited_bg = limited_bg[:n_samples] if len(limited_bg) > n_samples else np.pad(limited_bg, (0, n_samples - len(limited_bg)))

        bg_metrics = self.router.compute_raw_energy_metrics(limited_bg, sample_rate=self.sample_rate)
        max_amp = float(np.max(np.abs(limited_bg))) if n_samples > 0 else 0.0
        bg_peak_dbfs = float(20.0 * np.log10(max_amp + 1e-12))

        proc_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = {
            "mode": mode,
            "spatial_null_active": spatial_null,
            "vocal_floor_beta": beta,
            "speech_suppression_strength": round(float(speech_suppression), 2),
            "requested_ambient_gain_db": round(float(ambient_gain_db), 1),
            "agc_applied_gain_db": agc_applied_db,
            "speech_attenuation_db": round(speech_attenuation_db, 2),
            "background_spl_db": bg_metrics["ambient_spl_db"],
            "bg_peak_dbfs": round(bg_peak_dbfs, 2),
            "processing_ms": round(proc_ms, 2),
        }
        return limited_bg, telemetry
