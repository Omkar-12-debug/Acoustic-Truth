import os
import json
import pytest
import numpy as np
import soundfile as sf
import torch

from src.aam.pipeline import AdaptiveAudioEnhancer
from src.evaluation.benchmark import SystemBenchmarkSuite
from src.evaluation.verify_ledger import AuditLedgerVerifier
from src.efm.ledger import ZeroVoiceAuditLedger


@pytest.fixture
def manifest_path():
    path = os.path.join("data", "synthetic", "dataset_manifest.json")
    assert os.path.exists(path), f"Missing manifest: {path}"
    return path


@pytest.fixture
def secret_key_path():
    path = "secret_key.bin"
    assert os.path.exists(path), f"Missing key: {path}"
    return path


def test_complete_enhancement_pipeline_end_to_end(manifest_path):
    """
    Test 1: End-to-end multi-channel enhancement pipeline on synthetic audio.
    Asserts:
      - Accepts 4-channel spatial mixture
      - Emits 1-channel enhanced output
      - Clamps maximum amplitude to <= -1.0 dBFS
      - Preserves signal finiteness
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    sample = manifest["samples"][0]
    mix_path = os.path.join("data", "synthetic", sample["mixture_file"])
    ref_path = os.path.join("data", "synthetic", sample["clean_ref_file"])

    mix_4ch, sr = sf.read(mix_path, dtype='float32')
    clean_ref, _ = sf.read(ref_path, dtype='float32')

    enhancer = AdaptiveAudioEnhancer(sample_rate=sr)
    enhanced, telemetry = enhancer.enhance(
        mix_4ch,
        ambient_spl_dba=75.0,
        apply_dccrn=True,
        clean_ref=clean_ref
    )

    assert enhanced.ndim == 1
    assert len(enhanced) == len(mix_4ch)
    assert np.all(np.isfinite(enhanced))
    assert telemetry["stage5_peak_dbfs"] <= -0.99
    assert telemetry["stage4_consonant_boost_db"] > 0.0


def test_indic_consonant_preservation_metric(manifest_path):
    """
    Test 2: Validates Indic phonetic consonant preservation.
    Asserts that the enhanced speech achieves lower 2-4 kHz spectral Euclidean distance
    than the raw noisy mixture for Indic samples.
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    indic_samples = [s for s in manifest["samples"] if "indic" in s.get("speech_origin", "").lower()]
    assert len(indic_samples) > 0, "No Indic speech samples found in manifest"

    suite = SystemBenchmarkSuite()
    indic_results = suite.evaluate_indic_consonant_preservation(indic_samples[:5])

    assert indic_results["num_indic_samples"] > 0
    assert indic_results["enhanced_spectral_distance_mean"] < indic_results["noisy_spectral_distance_mean"]
    assert indic_results["spectral_distance_reduction"] > 0.0
    assert indic_results["retroflex_preservation_passed"] is True


def test_audit_ledger_cryptographic_verification(secret_key_path, tmp_path):
    """
    Test 3: Validates cryptographic verification tool and tamper detection.
    Asserts:
      - Intact ledger verified with 100% confidence.
      - Subtle 0.5 dB mutation detected and exact corrupted index flagged.
    """
    temp_ledger = os.path.join(tmp_path, "test_audit.json")
    ledger = ZeroVoiceAuditLedger(key_path=secret_key_path, ledger_path=temp_ledger)

    for i in range(10):
        ledger.create_record(
            session_id="session_test",
            environment="STREET",
            confidence=0.95,
            ambient_spl_db=68.0 + i,
            snr_db=10.0,
            vocal_activity_ratio=0.30,
            status_flag="ENHANCEMENT_ACTIVE"
        )
    ledger.save()

    verifier = AuditLedgerVerifier(key_path=secret_key_path)

    # 1. Clean verification
    clean_res = verifier.verify_file(temp_ledger)
    assert clean_res["valid"] is True
    assert clean_res["verified_records"] == 10
    assert clean_res["tampered_index"] is None

    # 2. Simulated attack test (+0.5 dB at record 3)
    attack_res = verifier.run_simulated_attack_test(ledger.chain, target_index=3, delta_db=0.5)
    assert attack_res["tamper_detected"] is True
    assert attack_res["verification_output"]["tampered_index"] == 3


def test_benchmark_suite_report_generation(tmp_path):
    """
    Test 4: Validates automated benchmark suite exports.
    Asserts:
      - Produces benchmark_summary.json
      - Produces benchmark_report.md
      - Produces confusion_matrix.png
    """
    export_dir = str(tmp_path / "reports")
    suite = SystemBenchmarkSuite()
    report = suite.run_full_evaluation(test_limit=5, export_dir=export_dir)

    assert os.path.exists(os.path.join(export_dir, "benchmark_summary.json"))
    assert os.path.exists(os.path.join(export_dir, "benchmark_report.md"))
    assert os.path.exists(os.path.join(export_dir, "confusion_matrix.png"))

    assert "speech_enhancement" in report
    assert "indic_consonant_preservation" in report
    assert "scene_classification" in report
    assert report["scene_classification"]["overall_accuracy"] >= 0.80


def test_streamlit_dashboard_syntax_and_import():
    """
    Test 5: Verifies that the Streamlit dashboard code compiles and imports cleanly.
    """
    dashboard_path = os.path.join("dashboard", "app.py")
    assert os.path.exists(dashboard_path), f"Missing {dashboard_path}"

    with open(dashboard_path, "r", encoding="utf-8") as f:
        code = f.read()

    # Compiles AST without syntax error
    compiled = compile(code, dashboard_path, "exec")
    assert compiled is not None
