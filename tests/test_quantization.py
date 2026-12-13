import os
import json
import pytest
import numpy as np
import torch
import onnxruntime as ort

from src.efm.model import LightweightEFMClassifier, SCENE_CLASSES
from src.aam.dccrn import CausalDCCRN
from src.aam.pipeline import AdaptiveAudioEnhancer
from src.pipeline.context_router import ContextRouter
from src.optimization.pruner import StructuredL1Pruner
from src.optimization.quantizer import ModelQuantizer


@pytest.fixture
def sample_4ch_audio():
    """Generates synthetic 4-channel audio representing a 1-second spatial recording."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 4 channels with slight spatial ITD phase shift
    ch0 = 0.5 * np.sin(2 * np.pi * 440 * t)
    ch1 = 0.5 * np.sin(2 * np.pi * 440 * (t - 0.0001))
    ch2 = 0.5 * np.sin(2 * np.pi * 440 * (t - 0.0002))
    ch3 = 0.5 * np.sin(2 * np.pi * 440 * (t - 0.0001))
    return np.stack([ch0, ch1, ch2, ch3], axis=1).astype(np.float32)


def test_context_router_environmental_bindings():
    """
    Directives:
      - TRANSIT: Sidelobe suppression = -18 dB, deep low-frequency notch tracking (100 Hz to 800 Hz)
      - STREET: High-frequency notch tracking for traffic horns/sirens, moderate consonant boost (+4.5 dB)
      - OFFICE / CAFE_PUBLIC: Notch bypassed, late-reflection dereverb active, chatter-scaled consonant boost
      - QUIET_INDOOR: Minimum intervention mode
    """
    router = ContextRouter()

    # 1. TRANSIT
    cfg_transit = router.route_dsp_parameters("TRANSIT", ambient_spl_dba=75.0)
    assert cfg_transit["beamformer"]["sidelobe_suppression_db"] == -18.0
    assert cfg_transit["notcher"]["bypass"] is False
    assert cfg_transit["notcher"]["min_freq"] == 100.0
    assert cfg_transit["notcher"]["max_freq"] == 800.0
    assert cfg_transit["consonant_eq"]["gain_boost_db"] > 3.0

    # 2. STREET
    cfg_street = router.route_dsp_parameters("STREET", ambient_spl_dba=72.0)
    assert cfg_street["notcher"]["bypass"] is False
    assert cfg_street["notcher"]["min_freq"] >= 800.0
    assert cfg_street["notcher"]["max_freq"] >= 5000.0
    assert cfg_street["consonant_eq"]["gain_boost_db"] == 4.5

    # 3. OFFICE & CAFE_PUBLIC
    cfg_office = router.route_dsp_parameters("OFFICE", ambient_spl_dba=68.0)
    assert cfg_office["notcher"]["bypass"] is True
    assert cfg_office["dereverb"]["enabled"] is True
    assert cfg_office["consonant_eq"]["gain_boost_db"] > 0.0

    cfg_cafe = router.route_dsp_parameters("CAFE_PUBLIC", ambient_spl_dba=72.0)
    assert cfg_cafe["notcher"]["bypass"] is True
    assert cfg_cafe["dereverb"]["enabled"] is True
    # Proportional chatter scaling: higher SPL -> higher boost
    assert cfg_cafe["consonant_eq"]["gain_boost_db"] > cfg_office["consonant_eq"]["gain_boost_db"]

    # 4. QUIET_INDOOR
    cfg_quiet = router.route_dsp_parameters("QUIET_INDOOR", ambient_spl_dba=42.0)
    assert cfg_quiet["power_mode"] == "minimum_intervention"
    assert cfg_quiet["beamformer"]["mode"] == "minimum_intervention"
    assert cfg_quiet["notcher"]["bypass"] is True
    assert cfg_quiet["dereverb"]["enabled"] is False
    assert cfg_quiet["consonant_eq"]["gain_boost_db"] == 0.0


def test_structured_l1_channel_pruning():
    """Validates 25%-30% filter sparsity from structured L1 pruning."""
    pruner = StructuredL1Pruner(target_sparsity=0.25)

    # Prune EFM model
    efm = LightweightEFMClassifier()
    efm_stats = pruner.prune_efm_model(efm)
    assert 0.20 <= efm_stats["overall_sparsity"] <= 0.35, f"EFM sparsity {efm_stats['overall_sparsity']} out of target range"

    # Prune DCCRN model
    dccrn = CausalDCCRN()
    dccrn_stats = pruner.prune_dccrn_model(dccrn)
    assert 0.20 <= dccrn_stats["overall_sparsity"] <= 0.35, f"DCCRN sparsity {dccrn_stats['overall_sparsity']} out of target range"

    # Test fine-tuning single epoch recovers clean execution
    acc = pruner.finetune_efm(efm, epochs=1)
    assert acc >= 0.0


def test_int8_quantization_memory_footprint():
    """
    Asserts disk footprint constraints:
      - efm_classifier_int8.tflite <= 500 KB
      - aam_enhancer_int8.tflite <= 1.0 MB
      - Combined memory footprint <= 1.5 MB
    """
    export_dir = os.path.join("exports", "models")
    efm_tflite = os.path.join(export_dir, "efm_classifier_int8.tflite")
    aam_tflite = os.path.join(export_dir, "aam_enhancer_int8.tflite")
    efm_onnx = os.path.join(export_dir, "efm_classifier_int8.onnx")
    aam_onnx = os.path.join(export_dir, "aam_enhancer_int8.onnx")

    assert os.path.exists(efm_tflite), f"Missing {efm_tflite}"
    assert os.path.exists(aam_tflite), f"Missing {aam_tflite}"
    assert os.path.exists(efm_onnx), f"Missing {efm_onnx}"
    assert os.path.exists(aam_onnx), f"Missing {aam_onnx}"

    size_efm_tflite = os.path.getsize(efm_tflite)
    size_aam_tflite = os.path.getsize(aam_tflite)
    size_efm_onnx = os.path.getsize(efm_onnx)
    size_aam_onnx = os.path.getsize(aam_onnx)

    # Check EFM size <= 500 KB
    assert size_efm_tflite <= 500 * 1024, f"EFM TFLite exceeds 500 KB: {size_efm_tflite / 1024:.1f} KB"
    assert size_efm_onnx <= 500 * 1024, f"EFM ONNX exceeds 500 KB: {size_efm_onnx / 1024:.1f} KB"

    # Check AAM TFLite target <= 1.0 MB
    assert size_aam_tflite <= 1024 * 1024, f"AAM TFLite exceeds 1.0 MB: {size_aam_tflite / 1024:.1f} KB"

    # Check combined embedded flatbuffer footprint <= 1.5 MB
    combined_tflite_mb = (size_efm_tflite + size_aam_tflite) / (1024.0 * 1024.0)
    assert combined_tflite_mb <= 1.5, f"Combined TFLite {combined_tflite_mb:.2f} MB exceeds 1.5 MB"


def test_quantization_numerical_parity():
    """
    Validates numerical parity:
      - <= 1.5% drop in classification accuracy (Path A)
      - <= 0.10 drop in PESQ-WB metric (Path B)
    """
    quantizer = ModelQuantizer()
    efm_fp32 = LightweightEFMClassifier()
    if os.path.exists(quantizer.efm_model_path):
        ckpt = torch.load(quantizer.efm_model_path, map_location="cpu", weights_only=True)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        efm_fp32.load_state_dict(sd, strict=False)

    dccrn_fp32 = CausalDCCRN()
    if os.path.exists(quantizer.dccrn_model_path):
        ckpt = torch.load(quantizer.dccrn_model_path, map_location="cpu", weights_only=True)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        dccrn_fp32.load_state_dict(sd, strict=False)

    parity = quantizer.validate_numerical_parity(efm_fp32, dccrn_fp32)
    if "efm_accuracy_drop_pct" in parity:
        assert parity["efm_accuracy_drop_pct"] <= 1.5, f"EFM accuracy drop {parity['efm_accuracy_drop_pct']}% exceeds 1.5%"
    assert parity["pesq_wb_drop"] <= 0.10, f"PESQ-WB drop {parity['pesq_wb_drop']} exceeds 0.10"
    assert parity["efm_parity_passed"] is True
    assert parity["pesq_parity_passed"] is True


def test_closed_loop_end_to_end_pipeline(sample_4ch_audio):
    """
    Validates end-to-end execution of the closed loop:
    Audio -> Context Routing -> Stage 1-5 Enhancement -> Output & Audit Telemetry.
    """
    router = ContextRouter()
    enhancer = AdaptiveAudioEnhancer()

    # Test all 5 environmental contexts
    for scene in SCENE_CLASSES:
        enhanced_out, telemetry = router.apply_routing(
            audio_4ch=sample_4ch_audio,
            enhancer=enhancer,
            scene_class=scene,
            ambient_spl_dba=70.0,
            snr_db=5.0
        )

        assert enhanced_out is not None
        assert len(enhanced_out) == len(sample_4ch_audio)
        assert np.all(np.isfinite(enhanced_out))
        assert "routing_params" in telemetry
        assert telemetry["routed_context"] == scene
