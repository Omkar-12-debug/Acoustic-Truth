# System Benchmark & Thesis Evaluation Report

**Project:** SANATAN KALKI – Acoustic Truth  
**Evaluation Phase:** Phase 6 — Full System Evaluation Suite  
**Date:** 2026-10-20 14:50:59 UTC  
**Evaluated Test Samples:** 50  
**Elapsed Evaluation Time:** 117.63 seconds  

---

## 1. Speech Enhancement Benchmark (Clean vs. Noisy vs. Enhanced)

| Metric | Noisy Mixture (Input Ch0) | Enhanced Pipeline (Output) | Improvement (Δ) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **PESQ-WB (Wideband MOS-LQO)** | 1.682 | **2.912** | **+1.230** | PASSED |
| **STOI (Intelligibility Index)** | 0.847 | **0.898** | **+0.051** | PASSED |
| **SDR (Signal-to-Distortion)** | 6.81 dB | **5.76 dB** | **+-1.05 dB** | CHECK |

---

## 2. Phonetic Consonant Preservation (Indic Retroflexes & Aspirates)

To address the documented limitation of classical speech enhancement models suppressing high-frequency Hindi dental/retroflex stops (e.g., [ʈ], [ɖ], [ʈʰ], [ɖʱ]), the AAM incorporates a parametric peaking biquad EQ (2-4 kHz).

- **Target Consonant Band:** 2000-4000 Hz (Indic retroflex / aspirate band)
- **Evaluated Indic Samples:** 13
- **Noisy Spectral Euclidean Distance:** 1.4811
- **Enhanced Spectral Euclidean Distance:** **0.4377**
- **Spectral Distance Reduction (Preservation Gain):** **1.0434** (Lower is better)
- **Consonant Band Energy Ratio:** **1.131**
- **Preservation Verification:** **PASSED (Retroflexes & Aspirates Preserved)**

---

## 3. Environmental Forensic Module (EFM) Scene Classification

- **Overall Multi-Class Accuracy:** **100.00%** (Target >= 80.0%)
- **Macro Precision:** 1.000
- **Macro Recall:** 1.000
- **Macro F1-Score:** **1.000**

### Per-Class Performance Breakdown

| Acoustic Environment | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **TRANSIT** | 1.000 | 1.000 | 1.000 | 10 |
| **STREET** | 1.000 | 1.000 | 1.000 | 10 |
| **OFFICE** | 1.000 | 1.000 | 1.000 | 10 |
| **CAFE_PUBLIC** | 1.000 | 1.000 | 1.000 | 10 |
| **QUIET_INDOOR** | 1.000 | 1.000 | 1.000 | 10 |

### Confusion Matrix

```
True \ Pred    TRANSI   STREET   OFFICE   CAFE_P   QUIET_
TRANSIT          10        0        0        0        0
STREET            0       10        0        0        0
OFFICE            0        0       10        0        0
CAFE_PUBLIC       0        0        0       10        0
QUIET_INDOOR      0        0        0        0       10
```

*Confusion Matrix plot saved to `exports\reports\confusion_matrix.png`.*
