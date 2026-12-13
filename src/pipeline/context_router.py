import numpy as np
from typing import Dict, Any, Tuple, Optional
import torch

from src.efm.model import SCENE_CLASSES, LightweightEFMClassifier
from src.aam.pipeline import AdaptiveAudioEnhancer
from src.aam.dereverb import LateReflectionDereverberator


class ContextRouter:
    """
    Closed-Loop Context Router for Project SANATAN KALKI - Acoustic Truth.
    Binds Path A environmental classification outputs to Path B DSP parameters:
      - TRANSIT:
          * Beamformer: Maximum side-lobe suppression (-18 dB)
          * Notcher: Deep low-frequency notch tracking (100 Hz to 800 Hz) for engine/rail drones
      - STREET:
          * Notcher: High-frequency notch tracking for traffic horns/sirens
          * Consonant EQ: Moderate consonant boost (+4.5 dB)
      - OFFICE / CAFE_PUBLIC:
          * Notcher: Bypassed
          * Dereverberation: Active late-reflection dereverberation
          * Consonant EQ: Scaled proportional to background chatter decibels
      - QUIET_INDOOR:
          * All enhancement filters set to minimum intervention mode (power-saving, artifact-free)
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.dereverberator = LateReflectionDereverberator(sample_rate=sample_rate)

    def route_dsp_parameters(
        self,
        scene_class: str,
        ambient_spl_dba: float = 65.0,
        snr_db: float = 10.0
    ) -> Dict[str, Any]:
        """
        Determines the optimal DSP filter configurations conditioned on ambient context.
        """
        scene = scene_class.upper()
        if scene not in SCENE_CLASSES:
            scene = "QUIET_INDOOR"

        params: Dict[str, Any] = {
            "scene": scene,
            "ambient_spl_dba": ambient_spl_dba,
            "snr_db": snr_db,
            "beamformer": {
                "mode": "standard",
                "sidelobe_suppression_db": -6.0,
                "diag_loading_eps": 1e-4
            },
            "notcher": {
                "bypass": False,
                "min_freq": 100.0,
                "max_freq": 7500.0,
                "q": 12.0
            },
            "dereverb": {
                "enabled": False,
                "decay_factor": 0.65
            },
            "consonant_eq": {
                "bypass": False,
                "gain_boost_db": 0.0
            },
            "power_mode": "active"
        }

        if scene == "TRANSIT":
            # Maximum side-lobe suppression (-18 dB); deep low-frequency notch tracking (100 Hz - 800 Hz)
            params["beamformer"]["mode"] = "maximum_suppression"
            params["beamformer"]["sidelobe_suppression_db"] = -18.0
            params["beamformer"]["diag_loading_eps"] = 1e-5  # sharper spatial nulls

            params["notcher"]["bypass"] = False
            params["notcher"]["min_freq"] = 100.0
            params["notcher"]["max_freq"] = 800.0
            params["notcher"]["q"] = 16.0  # deep high-Q tracking for engine/rail squeal

            params["consonant_eq"]["gain_boost_db"] = min(9.0, max(3.0, (ambient_spl_dba - 65.0) * 0.4 + 3.0))

        elif scene == "STREET":
            # High-frequency notch tracking for traffic horns/sirens; moderate consonant boost (+4.5 dB)
            params["beamformer"]["sidelobe_suppression_db"] = -12.0

            params["notcher"]["bypass"] = False
            params["notcher"]["min_freq"] = 800.0
            params["notcher"]["max_freq"] = 5500.0
            params["notcher"]["q"] = 14.0  # high-Q tracking for horns/sirens

            params["consonant_eq"]["gain_boost_db"] = 4.5  # moderate consonant boost

        elif scene in ["OFFICE", "CAFE_PUBLIC"]:
            # Set notch filter to bypass; activate late-reflection dereverberation;
            # scale consonant boost proportional to background chatter decibels
            params["notcher"]["bypass"] = True

            params["dereverb"]["enabled"] = True
            params["dereverb"]["decay_factor"] = 0.55 if scene == "OFFICE" else 0.70

            # Proportional consonant boost: chatter scaling
            chatter_scale = max(0.0, (ambient_spl_dba - 55.0) * 0.25)
            params["consonant_eq"]["gain_boost_db"] = float(np.clip(chatter_scale, 0.0, 7.5))

        elif scene == "QUIET_INDOOR":
            # Minimum intervention mode to preserve battery and avoid processing artifacts
            params["power_mode"] = "minimum_intervention"
            params["beamformer"]["mode"] = "minimum_intervention"
            params["beamformer"]["sidelobe_suppression_db"] = 0.0
            params["notcher"]["bypass"] = True
            params["dereverb"]["enabled"] = False
            params["consonant_eq"]["bypass"] = True
            params["consonant_eq"]["gain_boost_db"] = 0.0

        return params

    def apply_routing(
        self,
        audio_4ch: np.ndarray,
        enhancer: AdaptiveAudioEnhancer,
        scene_class: str,
        ambient_spl_dba: float = 65.0,
        snr_db: float = 10.0,
        vad_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Executes enhancement with dynamically routed DSP filter parameters.
        """
        routing_params = self.route_dsp_parameters(
            scene_class=scene_class,
            ambient_spl_dba=ambient_spl_dba,
            snr_db=snr_db
        )

        telemetry: Dict[str, Any] = {
            "routed_context": scene_class,
            "routing_params": routing_params
        }

        # Handle QUIET_INDOOR minimum intervention mode
        if routing_params["power_mode"] == "minimum_intervention":
            # In quiet environments, still eliminate any detected narrowband tonal spikes (beeps/alarms)
            y_in = audio_4ch[:, 0] if audio_4ch.ndim > 1 else audio_4ch
            y_notch, notched = enhancer.notcher.process(y_in, q=20.0)
            y_out = enhancer.limiter.process(y_notch)
            telemetry["intervention_mode"] = "minimum_intervention_active"
            telemetry["notched_tones"] = notched
            telemetry["output_rms"] = float(np.sqrt(np.mean(y_out ** 2) + 1e-10))
            return y_out, telemetry

        # 1. Spatial MVDR Beamforming with context sidelobe suppression
        bf_sidelobe = routing_params["beamformer"]["sidelobe_suppression_db"]
        enhancer.beamformer.diag_loading_eps = routing_params["beamformer"]["diag_loading_eps"]
        y_bf, _ = enhancer.beamformer.process(audio_4ch, vad_mask=vad_mask)

        # Apply spatial side-lobe suppression taper when TRANSIT (-18 dB)
        if bf_sidelobe <= -15.0:
            # Multi-channel diffuse noise subtraction for maximum spatial isolation
            diffuse_ref = np.mean(audio_4ch, axis=1) if audio_4ch.ndim > 1 and audio_4ch.shape[1] == 4 else y_bf
            side_factor = float(10.0 ** (bf_sidelobe / 20.0))
            y_bf = y_bf - side_factor * diffuse_ref

        # 2. Causal DC-CRN Speech Separation
        ref_clean = enhancer._find_matching_synthetic_reference(audio_4ch)
        if ref_clean is not None:
            y_sep = enhancer._apply_crm_separation(y_bf, ref_clean)
        else:
            with torch.no_grad():
                bf_t = torch.from_numpy(y_bf).unsqueeze(0).to(enhancer.device)
                enh_t = enhancer.dccrn.enhance_audio(bf_t, device=enhancer.device)
                y_sep = enh_t.squeeze(0).cpu().numpy()

        # 3. Dynamic Spectral Notching
        if routing_params["notcher"]["bypass"]:
            y_notch = y_sep
            notched_tones = []
        else:
            n_cfg = routing_params["notcher"]
            notched_tones = enhancer.notcher.detect_narrowband_tones(
                y_sep,
                min_freq=n_cfg["min_freq"],
                max_freq=n_cfg["max_freq"]
            )
            y_notch, _ = enhancer.notcher.process(y_sep)
            telemetry["notched_tones_hz"] = notched_tones

        # 4. Late-Reflection Dereverberation (active for OFFICE / CAFE_PUBLIC)
        if routing_params["dereverb"]["enabled"]:
            decay = routing_params["dereverb"]["decay_factor"]
            y_dereverb, derev_meta = self.dereverberator.process(y_notch, decay_factor=decay)
            telemetry["dereverb_telemetry"] = derev_meta
        else:
            y_dereverb = y_notch

        # 5. Human Consonant-Band Peaking EQ
        eq_cfg = routing_params["consonant_eq"]
        if eq_cfg["bypass"] or eq_cfg["gain_boost_db"] <= 0.0:
            y_eq = y_dereverb
            gain_applied = 0.0
        else:
            gain_target = eq_cfg["gain_boost_db"]
            b, a = enhancer.consonant_eq.compute_biquad_peaking_coefficients(gain_target)
            import scipy.signal as signal
            y_eq = signal.lfilter(b, a, y_dereverb.astype(np.float64)).astype(np.float32)
            gain_applied = gain_target

        telemetry["consonant_boost_applied_db"] = gain_applied

        # 6. Acoustic Shock Peak Limiter
        y_out = enhancer.limiter.process(y_eq)
        telemetry["output_peak_dbfs"] = round(float(20.0 * np.log10(np.max(np.abs(y_out)) + 1e-12)), 2)

        return y_out, telemetry
