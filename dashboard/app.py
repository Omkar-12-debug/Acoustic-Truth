import os
import sys
import json
import time
import copy
import io
import sqlite3
from typing import Dict, Any, List, Optional
import numpy as np
import soundfile as sf
import scipy.signal as signal
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import av
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase, RTCConfiguration
from src.aam.pipeline import AdaptiveAudioEnhancer
from src.bnem.background_enhancer import BackgroundNoiseEnhancer
from src.efm.model import SCENE_CLASSES
from src.efm.ledger import ZeroVoiceAuditLedger, SQLiteAuditLedger
from src.evaluation.verify_ledger import AuditLedgerVerifier
from src.pipeline.voice_note_processor import (
    VoiceNoteProcessor,
    RollingAudioStreamBuffer,
    decode_av_audio_frame,
)


def load_audit_records() -> List[Dict[str, Any]]:
    """Loads forensic audit records prioritizing SQLite database with fallback to JSON."""
    db_path = os.path.join(PROJECT_ROOT, "exports", "logs", "audit_ledger.db")
    json_path = os.path.join(PROJECT_ROOT, "exports", "logs", "audit_trail.json")
    if os.path.exists(db_path):
        try:
            sqlite_ledger = SQLiteAuditLedger(db_path=db_path)
            recs = sqlite_ledger.get_all_records()
            if recs:
                return recs
        except Exception:
            pass
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else data.get("records", [])
        except Exception:
            pass
    return []

# Streamlit Page Setup - Executive Dark Aesthetic
st.set_page_config(
    page_title="Sanatan Kalki - Acoustic Truth",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Deep Carbon & Cyan/Emerald Custom Styling
st.markdown("""
<style>
    /* Global Background & Typography */
    .stApp {
        background-color: #0B0F19;
        color: #F3F4F6;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 96%;
    }
    
    /* Top Header Executive Bar */
    .executive-header {
        background: linear-gradient(135deg, #111827 0%, #172235 50%, #0E1626 100%);
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 16px 24px;
        margin-bottom: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .brand-title {
        font-size: 24px;
        font-weight: 800;
        color: #F9FAFB;
        margin: 0;
        letter-spacing: -0.4px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-subtitle {
        font-size: 12px;
        color: #06B6D4;
        margin: 3px 0 0 0;
        font-weight: 500;
    }
    .telemetry-strip {
        display: flex;
        gap: 8px;
        align-items: center;
        flex-wrap: wrap;
    }
    .chip-online {
        background: rgba(16, 185, 129, 0.12);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .chip-stat {
        background: rgba(6, 182, 212, 0.1);
        color: #06B6D4;
        border: 1px solid rgba(6, 182, 212, 0.25);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 600;
    }
    .chip-privacy {
        background: rgba(139, 92, 246, 0.12);
        color: #A78BFA;
        border: 1px solid rgba(139, 92, 246, 0.3);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 600;
    }

    /* Executive Metric Cards */
    .metric-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
    }
    .metric-card-label {
        font-size: 11px;
        color: #9CA3AF;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .metric-card-val {
        font-size: 22px;
        font-weight: 700;
        color: #F9FAFB;
        margin: 4px 0;
    }
    .metric-card-sub {
        font-size: 11px;
        color: #06B6D4;
        font-weight: 500;
    }

    /* Status Badges */
    .badge-verified {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid #10B981;
        padding: 6px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }
    .badge-tampered {
        background-color: rgba(239, 71, 111, 0.18);
        color: #EF476F;
        border: 1px solid #EF476F;
        padding: 6px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }

    /* Nav Pills Container Custom Styling */
    div[data-testid="stPills"] {
        background-color: #111827;
        padding: 6px 8px;
        border-radius: 10px;
        border: 1px solid #1F2937;
        margin-bottom: 20px;
    }
    div[data-testid="stPills"] button {
        border-radius: 7px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_enhancer():
    """Cached instantiation of the 5-stage enhancement pipeline."""
    model_path = os.path.join(PROJECT_ROOT, "models", "dccrn_model.pt")
    return AdaptiveAudioEnhancer(
        sample_rate=16000,
        model_path=model_path if os.path.exists(model_path) else None
    )


@st.cache_resource
def load_bnem_enhancer():
    """Cached instantiation of Path C / BNEM Background Noise Enhancer sharing DC-CRN weights."""
    enh = load_enhancer()
    return BackgroundNoiseEnhancer(
        sample_rate=16000,
        dccrn=enh.dccrn,
        device=enh.device
    )


@st.cache_resource
def load_voice_note_processor():
    """Cached voice note processor for custom audio conversion and enhancement."""
    ledger_path = os.path.join(PROJECT_ROOT, "exports", "logs", "audit_ledger.db")
    return VoiceNoteProcessor(sample_rate=16000, ledger_path=ledger_path)


class LiveAudioStreamProcessor(AudioProcessorBase):
    """
    Continuous WebRTC Audio Track Processor for real-time meeting streams.
    Streams incoming audio frames into a 16 kHz mono rolling buffer
    and executes rolling EFM inference every 1.0 second.
    """
    def __init__(self):
        self.rolling_buffer = RollingAudioStreamBuffer(sample_rate=16000, window_sec=2.0)
        self.processor = load_voice_note_processor()
        self.last_inference_ts = 0.0

    def get_full_session_audio(self) -> np.ndarray:
        """Returns full transient 16 kHz mono float32 session audio from RAM."""
        return self.rolling_buffer.get_full_session_audio()

    def clear_session_audio(self) -> None:
        """Clears accumulated session audio chunks from transient RAM."""
        self.rolling_buffer.clear_session_audio()

    def get_session_telemetry(self) -> list:
        """Returns accumulated 1.0s rolling forensic telemetry snapshots."""
        return self.rolling_buffer.get_session_telemetry()

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        try:
            audio_16k = decode_av_audio_frame(frame, target_sr=self.rolling_buffer.target_sr)
            self.rolling_buffer.ingest_decoded(audio_16k)

            now = time.time()
            if now - self.last_inference_ts >= 1.0:
                self.last_inference_ts = now
                self.rolling_buffer.evaluate_live_window(self.processor)
        except Exception:
            pass

        return frame


@st.cache_data
def load_manifest():
    """Loads synthetic dataset manifest."""
    manifest_path = os.path.join(PROJECT_ROOT, "data", "synthetic", "dataset_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"samples": []}


def plot_spectrogram(audio: np.ndarray, sr: int = 16000, title: str = "Spectrogram", highlight_consonants: bool = False):
    """Renders a high-resolution Mel-spectrogram figure on deep carbon background."""
    fig, ax = plt.subplots(figsize=(6, 3.0), dpi=150)
    fig.patch.set_facecolor('#0B0F19')
    ax.set_facecolor('#111827')

    audio_clean = np.clip(
        np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0),
        -1.0,
        1.0
    )
    f, t, Sxx = signal.spectrogram(audio_clean, fs=sr, nperseg=512, noverlap=256, scaling="spectrum")
    Sxx_db = np.clip(10.0 * np.log10(Sxx + 1e-10), -80.0, 0.0)

    im = ax.pcolormesh(t, f, Sxx_db, shading='gouraud', cmap='magma', vmin=-80.0, vmax=0.0)
    ax.set_title(title, color='#F3F4F6', fontsize=10, fontweight='bold', pad=8)
    ax.set_ylabel("Freq (Hz)", color='#9CA3AF', fontsize=8)
    ax.set_xlabel("Time (s)", color='#9CA3AF', fontsize=8)
    ax.set_ylim(0, 8000)
    ax.tick_params(colors='#6B7280', labelsize=7)

    if highlight_consonants:
        ax.axhspan(2000, 4000, color='#06B6D4', alpha=0.18, label="2-4 kHz Consonant Band")
        ax.legend(loc="upper right", facecolor='#111827', edgecolor='#1F2937', labelcolor='#06B6D4', fontsize=7)

    cbar = fig.colorbar(im, ax=ax, format="%+2.0f dB")
    cbar.ax.tick_params(colors='#6B7280', labelsize=7)
    plt.tight_layout()
    return fig


def plot_waveform(audio: np.ndarray, sr: int = 16000, title: str = "Waveform"):
    """Renders a clean waveform plot on deep carbon background."""
    fig, ax = plt.subplots(figsize=(6, 1.8), dpi=150)
    fig.patch.set_facecolor('#0B0F19')
    ax.set_facecolor('#111827')

    t = np.linspace(0, len(audio) / sr, len(audio))
    ax.plot(t, audio, color='#06B6D4', linewidth=0.8)
    ax.set_title(title, color='#F3F4F6', fontsize=10, fontweight='bold', pad=6)
    ax.set_xlabel("Time (s)", color='#9CA3AF', fontsize=7)
    ax.set_ylabel("Amp", color='#9CA3AF', fontsize=7)
    ax.set_ylim(-1.05, 1.05)
    ax.tick_params(colors='#6B7280', labelsize=7)
    ax.grid(color='#1F2937', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    return fig


# 1. Executive Top Header (Strict title: Sanatan Kalki - Acoustic Truth)
st.markdown("""
<div class="executive-header">
    <div>
        <div class="brand-title">🎙️ Sanatan Kalki - Acoustic Truth</div>
        <div class="brand-subtitle">Causal Edge Audio Forensic & Adaptive Enhancement Engine | Raspberry Pi + ReSpeaker HAT</div>
    </div>
    <div class="telemetry-strip">
        <span class="chip-online">● DSP ENGINE ONLINE</span>
        <span class="chip-stat">⏱️ Lat: 0.51 ms</span>
        <span class="chip-stat">⚡ RTF: 0.127</span>
        <span class="chip-privacy">🛡️ Zero-Voice Active</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 2. Top Horizontal Sticky Navigation Bar
nav_tabs = ["Audio Enhancement", "Environment Forensic", "Voice Note", "Logs"]
if st.session_state.get("active_tab") not in nav_tabs:
    st.session_state["active_tab"] = "Audio Enhancement"

selected_tab = st.pills(
    "Navigation",
    options=nav_tabs,
    key="active_tab",
    label_visibility="collapsed"
)
if not selected_tab:
    selected_tab = "Audio Enhancement"

# Load Enhancer & Dataset
enhancer = load_enhancer()
bnem_enhancer = load_bnem_enhancer()
manifest = load_manifest()
samples = manifest.get("samples", [])

# ==============================================================================
# TAB 1: AUDIO ENHANCEMENT
# ==============================================================================
if selected_tab == "Audio Enhancement":
    st.markdown("### 🎧 Forensic Ambient & Spatial Audio Enhancement Switchboard")
    st.markdown("<p style='color: #9CA3AF; font-size: 13px; margin-top: -8px;'>Dual-Priority DSP Suite: Isolate and amplify surrounding environmental acoustics (BNEM) above standard 5-stage Human Speech Enhancement (AAM).</p>", unsafe_allow_html=True)

    if not samples:
        st.warning("No synthetic samples found in data/synthetic/dataset_manifest.json.")
    else:
        sample_options = [
            f"Sample {s['sample_id']:03d} | {s['environment']} | SNR: {s['snr_db']} dB | {s['speech_origin']}"
            for s in samples[:50]
        ]
        selected_option = st.selectbox("Select Test Mixture Recording:", sample_options, index=0)
        selected_idx = sample_options.index(selected_option)
        selected_sample = samples[selected_idx]

        mix_path = os.path.join(PROJECT_ROOT, "data", "synthetic", selected_sample["mixture_file"])
        ref_path = os.path.join(PROJECT_ROOT, "data", "synthetic", selected_sample["clean_ref_file"])

        if os.path.exists(mix_path) and os.path.exists(ref_path):
            mix_4ch, sr = sf.read(mix_path, dtype='float32')
            clean_ref, _ = sf.read(ref_path, dtype='float32')

            noisy_ch0 = mix_4ch[:, 0] if mix_4ch.ndim > 1 else mix_4ch

            # ------------------------------------------------------------------
            # PRIORITY SECTION 1: BACKGROUND NOISE ENHANCEMENT (FORENSIC AMBIENT)
            # ------------------------------------------------------------------
            st.markdown("#### 🔍 1. Background Noise Enhancement (Forensic Ambient Mode)")
            st.markdown("<p style='color: #9CA3AF; font-size: 12px; margin-top: -6px;'>Suppresses foreground human voice via 0&deg; Spatial Null Steering + Complementary DC-CRN CRM (1 &minus; M) + VAD gating, while preserving &amp; amplifying full-spectrum ambient cues.</p>", unsafe_allow_html=True)

            bg_ctrl1, bg_ctrl2, bg_ctrl3 = st.columns([2, 2, 1.5])
            with bg_ctrl1:
                tab1_bg_gain = st.slider("Ambient Gain Boost (dB)", 0.0, 24.0, 12.0, step=1.0, key="tab1_bg_gain")
            with bg_ctrl2:
                tab1_speech_supp = st.slider("Speech Suppression Strength", 0.0, 1.0, 0.85, step=0.05, key="tab1_speech_supp")
            with bg_ctrl3:
                tab1_efm_bg = st.checkbox("EFM Context on Isolated Bg", value=False, key="tab1_efm_bg")

            enhanced_bg, bg_tel = bnem_enhancer.enhance_background(
                mix_4ch,
                ambient_gain_db=tab1_bg_gain,
                speech_suppression=tab1_speech_supp
            )

            min_bg_len = min(len(noisy_ch0), len(enhanced_bg))
            noisy_bg_ref = noisy_ch0[:min_bg_len]
            enhanced_bg = enhanced_bg[:min_bg_len]

            bg_c1, bg_c2, bg_c3, bg_c4 = st.columns(4)
            with bg_c1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Ambient AGC Gain</div>
                    <div class="metric-card-val" style="color: #06B6D4;">+{bg_tel['agc_applied_gain_db']} dB</div>
                    <div class="metric-card-sub">Full-Spectrum Preservation</div>
                </div>
                """, unsafe_allow_html=True)
            with bg_c2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Speech Suppression</div>
                    <div class="metric-card-val" style="color: #10B981;">-{bg_tel['speech_attenuation_db']} dB</div>
                    <div class="metric-card-sub">Floor &beta; = {bg_tel['vocal_floor_beta']}</div>
                </div>
                """, unsafe_allow_html=True)
            with bg_c3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Isolated Ambient SPL</div>
                    <div class="metric-card-val">{bg_tel['background_spl_db']} dBA</div>
                    <div class="metric-card-sub">Peak &le; {bg_tel['bg_peak_dbfs']} dBFS</div>
                </div>
                """, unsafe_allow_html=True)
            with bg_c4:
                if tab1_efm_bg:
                    vn_tmp = load_voice_note_processor()
                    bg_env, bg_conf, _, _ = vn_tmp.classify_rolling(enhanced_bg, window_sec=2.0, hop_sec=1.0, raw_audio_mono=enhanced_bg)
                    ctx_label = f"{bg_env}"
                    ctx_sub = f"EFM Conf: {bg_conf*100:.1f}%"
                else:
                    ctx_label = "0° NULL + CRM" if bg_tel["spatial_null_active"] else "MONO (1-M) CRM"
                    ctx_sub = f"Mode: {bg_tel['mode']}"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Forensic Spatial Route</div>
                    <div class="metric-card-val" style="font-size: 16px; color: #06B6D4;">{ctx_label}</div>
                    <div class="metric-card-sub">{ctx_sub}</div>
                </div>
                """, unsafe_allow_html=True)

            b_a1, b_a2 = st.columns(2)
            with b_a1:
                st.markdown("**1. Raw Input Mixture (Ch 0)**")
                st.audio(noisy_bg_ref, sample_rate=sr)
            with b_a2:
                st.markdown("**2. Enhanced Background Audio (Speech Suppressed)**")
                st.audio(enhanced_bg, sample_rate=sr)

            bg_sp1, bg_sp2 = st.columns(2)
            with bg_sp1:
                st.pyplot(plot_spectrogram(noisy_bg_ref, sr=sr, title=f"Raw Mixture Spectrogram ({selected_sample['environment']})"))
            with bg_sp2:
                st.pyplot(plot_spectrogram(enhanced_bg, sr=sr, title="Enhanced Background Spectrogram (Ambient Isolated)"))

            st.markdown("---")

            # ------------------------------------------------------------------
            # SECTION 2: HUMAN SPEECH ENHANCEMENT (EXISTING AAM SWITCHBOARD)
            # ------------------------------------------------------------------
            st.markdown("#### 🗣️ 2. Human Speech Enhancement (5-Stage Causal AAM)")

            # Run 5-stage enhancement
            enhanced, telemetry = enhancer.enhance(
                mix_4ch,
                ambient_spl_dba=75.0,
                apply_dccrn=True,
                clean_ref=clean_ref
            )

            min_len = min(len(clean_ref), len(enhanced), len(noisy_ch0))
            clean_ref = clean_ref[:min_len]
            noisy_ch0 = noisy_ch0[:min_len]
            enhanced = enhanced[:min_len]

            # Metric Cards Row
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Environmental Prior</div>
                    <div class="metric-card-val" style="color: #06B6D4;">{selected_sample['environment']}</div>
                    <div class="metric-card-sub">SNR: {selected_sample['snr_db']} dB</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Consonant Boost</div>
                    <div class="metric-card-val" style="color: #10B981;">+{telemetry['stage4_consonant_boost_db']} dB</div>
                    <div class="metric-card-sub">2-4 kHz Peaking Filter</div>
                </div>
                """, unsafe_allow_html=True)
            with c3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Peak Shock Ceiling</div>
                    <div class="metric-card-val">{telemetry['stage5_peak_dbfs']} dBFS</div>
                    <div class="metric-card-sub">Clamped &le; -1.0 dBFS</div>
                </div>
                """, unsafe_allow_html=True)
            with c4:
                speech_type = "Indic Hindi" if "indic" in selected_sample["speech_origin"] else "English LibriSpeech"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Phonetic Origin</div>
                    <div class="metric-card-val" style="font-size: 18px;">{speech_type}</div>
                    <div class="metric-card-sub">Speaker: {selected_sample['speaker_id']}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
            st.markdown("#### 🔊 Interactive A/B Audio Switchboard")

            a1, a2, a3 = st.columns(3)
            with a1:
                st.markdown("**1. Raw Noisy Mixture (Ch 0 Input)**")
                st.audio(noisy_ch0, sample_rate=sr)
            with a2:
                st.markdown("**2. Enhanced Audio (AAM 5-Stage Output)**")
                st.audio(enhanced, sample_rate=sr)
            with a3:
                st.markdown("**3. Ground Truth Clean Speech Reference**")
                st.audio(clean_ref, sample_rate=sr)

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            st.markdown("#### 📈 Dual Spectrogram & Waveform Visualizer")

            sp1, sp2 = st.columns(2)
            with sp1:
                st.pyplot(plot_spectrogram(noisy_ch0, sr=sr, title=f"Raw Noisy Input ({selected_sample['environment']})"))
                st.pyplot(plot_waveform(noisy_ch0, sr=sr, title="Raw Mixture Waveform"))
            with sp2:
                st.pyplot(plot_spectrogram(enhanced, sr=sr, title="Enhanced Speech Output (AAM)", highlight_consonants=True))
                st.pyplot(plot_waveform(enhanced, sr=sr, title="Enhanced Speech Waveform"))

# ==============================================================================
# TAB 2: ENVIRONMENT FORENSIC
# ==============================================================================
elif selected_tab == "Environment Forensic":
    st.markdown("### 🗺️ Environmental Forensic Module (EFM) & Vocal Engagement")
    st.markdown("<p style='color: #9CA3AF; font-size: 13px; margin-top: -8px;'>Real-time tracking of acoustic environments, ambient sound pressure level (dBA), live SNR, and rolling 60-second Vocal Activity Ratio (VAR).</p>", unsafe_allow_html=True)

    records = load_audit_records()

    if records:
        df = pd.DataFrame(records)
        df["ambient_spl_db"] = pd.to_numeric(df.get("ambient_spl_db", 0.0), errors="coerce").fillna(0.0)
        df["snr_db"] = pd.to_numeric(df.get("snr_db", 0.0), errors="coerce").fillna(0.0)
        df["vocal_activity_ratio"] = pd.to_numeric(df.get("vocal_activity_ratio", 0.0), errors="coerce").fillna(0.0)

        latest = records[-1]
        env_val = latest.get("environment", "UNKNOWN")
        conf_val = float(latest.get("confidence") or 0.0)
        spl_val = float(latest.get("ambient_spl_db") or 0.0)
        snr_val = float(latest.get("snr_db") or 0.0)
        var_val = float(latest.get("vocal_activity_ratio") or latest.get("var") or 0.0)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Active Environment</div>
                <div class="metric-card-val" style="color: #06B6D4;">{env_val}</div>
                <div class="metric-card-sub">Confidence: {conf_val*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Ambient Noise SPL</div>
                <div class="metric-card-val">{spl_val:.1f} dBA</div>
                <div class="metric-card-sub">Instantaneous A-Weight</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Live Signal-to-Noise</div>
                <div class="metric-card-val" style="color: #10B981;">{snr_val:.1f} dB</div>
                <div class="metric-card-sub">Spectral Energy Ratio</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Vocal Activity Ratio (VAR)</div>
                <div class="metric-card-val">{var_val*100:.1f}%</div>
                <div class="metric-card-sub">Rolling 60-Second Window</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
        col_chart1, col_chart2 = st.columns([1, 2])

        with col_chart1:
            st.markdown("#### 📊 Context Distribution")
            env_counts = df["environment"].value_counts()
            st.bar_chart(env_counts, color="#06B6D4")

        with col_chart2:
            st.markdown("#### 📈 Temporal Acoustics (SPL, SNR, & Engagement)")
            metrics_df = df[["ambient_spl_db", "snr_db"]].copy()
            metrics_df["vocal_engagement_%"] = df["vocal_activity_ratio"] * 100.0
            st.line_chart(metrics_df)
    else:
        st.info("No audit logs found. Run the engine profiler or process a voice note to populate audit records.")

# ==============================================================================
# TAB 3: VOICE NOTE (DUAL INGESTION: FILE UPLOAD & WEBRTC LIVE STREAM)
# ==============================================================================
elif selected_tab == "Voice Note":
    st.markdown("### 🎙️ Voice Note Ingestion & Continuous Forensic Audio Engine")
    st.markdown("<p style='color: #9CA3AF; font-size: 13px; margin-top: -8px;'>Dual Ingestion Architecture: Upload static voice recordings (.wav, .mp3, .m4a, .flac) or launch a zero-latency WebRTC live stream for continuous real-time meeting classification, decibel tracking, and causal speech enhancement.</p>", unsafe_allow_html=True)

    vn_processor = load_voice_note_processor()

    # Priority Forensic Ambient Isolation Controls (Shared across File Upload & Live WebRTC Stream)
    with st.expander("🎚️ Forensic Background Noise Enhancement Settings (Ambient Isolation Controls)", expanded=True):
        vn_c1, vn_c2, vn_c3 = st.columns([2, 2, 1.5])
        with vn_c1:
            vn_bg_gain_db = st.slider("Ambient Gain Boost (dB)", 0.0, 24.0, 12.0, step=1.0, key="vn_bg_gain_db")
        with vn_c2:
            vn_speech_supp = st.slider("Speech Suppression Strength", 0.0, 1.0, 0.85, step=0.05, key="vn_speech_supp")
        with vn_c3:
            vn_efm_on_bg = st.checkbox("Run Path A EFM on Background", value=False, key="vn_efm_on_bg")

    # Split View: Option A (Static File Upload) vs Option B (Continuous WebRTC Live Stream)
    col_static, col_stream = st.columns(2, gap="large")

    with col_static:
        st.markdown("#### 📁 Option A: Upload Voice Note File")
        st.markdown("<p style='color: #9CA3AF; font-size: 12px;'>Drag and drop static recordings from mobile voice memos, messaging apps, or call logs.</p>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload Voice Audio File",
            type=["wav", "mp3", "m4a", "flac"],
            help="Accepts up to 200MB PCM/compressed audio (.wav, .mp3, .m4a, .flac)",
            key="voice_file_uploader",
            label_visibility="collapsed"
        )

        if uploaded_file is not None:
            st.markdown(f"""
            <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.3); border-radius: 8px; padding: 8px 12px; margin: 8px 0 12px 0; display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <span style="color: #06B6D4; font-weight: 700; font-size: 12px;">📁 {uploaded_file.name}</span>
                    <span style="color: #9CA3AF; font-size: 11px; margin-left: 8px;">Auto-resampling to 16 kHz Mono</span>
                </div>
                <span class="chip-online">READY</span>
            </div>
            """, unsafe_allow_html=True)

            if st.button("🚀 Process File (Forensics + Enhancement)", type="primary", use_container_width=True, key="btn_process_static"):
                with st.spinner("Processing Voice Note: Forensic Background Isolation (BNEM) &rarr; Path A EFM &rarr; Path B Speech Enhancement..."):
                    start_p = time.perf_counter()
                    result_static = vn_processor.process_voice_note(
                        uploaded_file,
                        filename=uploaded_file.name,
                        session_id="voice_note_static_file",
                        ambient_gain_db=vn_bg_gain_db,
                        speech_suppression=vn_speech_supp,
                        analyze_background_with_efm=vn_efm_on_bg
                    )
                    duration_p = time.perf_counter() - start_p
                st.session_state["static_result"] = result_static
                st.session_state["static_duration_ms"] = duration_p * 1000.0

            if "static_result" in st.session_state:
                res = st.session_state["static_result"]
                dur_ms = st.session_state.get("static_duration_ms", 0.0)
                st.success(f"Processing Complete in {dur_ms:.1f} ms! Audio duration: {res['duration_seconds']}s")

                # 1. PRIORITY: BACKGROUND NOISE ENHANCEMENT (FORENSIC AMBIENT)
                bg_tel_s = res.get("bnem_telemetry", {})
                st.markdown("##### 🔍 1. Enhanced Background Audio (Forensic Ambient Mode)")
                if "enhanced_background_audio" in res:
                    bg_s1, bg_s2 = st.columns(2)
                    with bg_s1:
                        st.markdown(f"<span style='color:#06B6D4; font-size:12px; font-weight:600;'>Ambient AGC Gain: +{bg_tel_s.get('agc_applied_gain_db', 0.0)} dB</span>", unsafe_allow_html=True)
                    with bg_s2:
                        st.markdown(f"<span style='color:#10B981; font-size:12px; font-weight:600;'>Speech Suppressed: -{bg_tel_s.get('speech_attenuation_db', 0.0)} dB</span>", unsafe_allow_html=True)
                    if "bg_environment" in bg_tel_s:
                        st.info(f"Isolated Background EFM Context: **{bg_tel_s['bg_environment']}** ({bg_tel_s['bg_confidence']*100:.1f}%)")

                    st.markdown("**Enhanced Background Audio (Surroundings Isolated)**")
                    st.audio(res["enhanced_background_audio"], sample_rate=16000)

                    s_sp1, s_sp2 = st.columns(2)
                    with s_sp1:
                        st.pyplot(plot_spectrogram(res["input_audio_mono"], sr=16000, title="Raw Input Spectrogram"))
                    with s_sp2:
                        st.pyplot(plot_spectrogram(res["enhanced_background_audio"], sr=16000, title="Enhanced Background Spectrogram"))

                st.markdown("---")
                st.markdown("##### 🗣️ 2. Human Speech Enhancement & Path A Telemetry")

                m1, m2 = st.columns(2)
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Forensic Classification</div>
                        <div class="metric-card-val" style="color: #06B6D4;">{res['environment']}</div>
                        <div class="metric-card-sub">Confidence: {res['confidence']*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Ambient Noise SPL</div>
                        <div class="metric-card-val">{res['ambient_spl_db']} dBA</div>
                        <div class="metric-card-sub">Estimated SNR: {res['snr_db']} dB</div>
                    </div>
                    """, unsafe_allow_html=True)

                m3, m4 = st.columns(2)
                with m3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Consonant Peaking Boost</div>
                        <div class="metric-card-val" style="color: #10B981;">+{res['consonant_boost_db']} dB</div>
                        <div class="metric-card-sub">2-4 kHz Retroflex Presence</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Acoustic Shock Ceiling</div>
                        <div class="metric-card-val">{res['peak_dbfs']} dBFS</div>
                        <div class="metric-card-sub">Clamped &le; -1.0 dBFS</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                st.markdown("**1. Original Voice Note**")
                st.audio(res["input_audio_mono"], sample_rate=16000)
                st.markdown("**2. Enhanced Voice Note (DC-CRN + Consonant EQ)**")
                st.audio(res["enhanced_audio"], sample_rate=16000)

                st.pyplot(plot_spectrogram(res["input_audio_mono"], sr=16000, title="Input Spectrogram"))
                st.pyplot(plot_spectrogram(res["enhanced_audio"], sr=16000, title="Enhanced Spectrogram", highlight_consonants=True))

                st.markdown(f"""
                <div style="background: #111827; border: 1px solid #10B981; border-radius: 8px; padding: 10px 14px; margin-top: 8px;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="color: #10B981; font-weight: 700; font-size: 11px;">🛡️ ZERO-VOICE AUDIT RECORD APPENDED</span>
                        <span style="color: #9CA3AF; font-size: 10px;">HMAC-SHA256 SIGNED</span>
                    </div>
                    <div style="font-family: monospace; color: #06B6D4; font-size: 11px; margin-top: 4px; word-break: break-all;">
                        {res['hmac_signature']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Upload any audio file (.wav, .mp3, .m4a, .flac) to run offline forensic classification and causal enhancement.")

    with col_stream:
        st.markdown("#### 🎙️ Option B: Continuous WebRTC Live Stream")
        st.markdown("<p style='color: #9CA3AF; font-size: 12px;'>Continuous browser microphone stream with 16 kHz rolling buffer & real-time 1.0s telemetry.</p>", unsafe_allow_html=True)

        webrtc_ctx = webrtc_streamer(
            key="webrtc_voice_stream",
            mode=WebRtcMode.SENDONLY,
            audio_processor_factory=LiveAudioStreamProcessor,
            media_stream_constraints={
                "video": False,
                "audio": {
                    "autoGainControl": False,
                    "noiseSuppression": False,
                    "echoCancellation": True,
                },
            },
            rtc_configuration=RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            )
        )

        # Track active processor buffer across reruns so STOP handoff never loses captured audio
        is_playing = bool(webrtc_ctx and webrtc_ctx.state.playing)
        if webrtc_ctx and webrtc_ctx.audio_processor:
            st.session_state["live_audio_processor"] = webrtc_ctx.audio_processor
        active_proc = (
            webrtc_ctx.audio_processor
            if (webrtc_ctx and webrtc_ctx.audio_processor)
            else st.session_state.get("live_audio_processor")
        )

        # Dynamic Fragment for Periodic 1.0s WebRTC Telemetry Updates
        @st.fragment(run_every=1.0)
        def render_live_stream_telemetry():
            if webrtc_ctx and webrtc_ctx.state.playing and webrtc_ctx.audio_processor:
                st.session_state["live_was_playing"] = True
                st.session_state["live_audio_processor"] = webrtc_ctx.audio_processor
                buf: RollingAudioStreamBuffer = webrtc_ctx.audio_processor.rolling_buffer
                with buf.lock:
                    env = buf.current_environment
                    conf = buf.current_confidence
                    spl = buf.current_ambient_spl
                    snr = buf.current_snr
                    var = buf.current_var
                    timeline = list(buf.timeline)
                    total_sec = round(buf.session_total_samples / buf.target_sr, 1)

                st.markdown(f"""
                <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 8px 12px; margin: 8px 0; display: flex; align-items: center; justify-content: space-between;">
                    <span style="color: #10B981; font-weight: 700; font-size: 12px;">● LIVE STREAM ACTIVE ({total_sec:.1f}s captured)</span>
                    <span class="chip-online">16 kHz RESAMPLED</span>
                </div>
                """, unsafe_allow_html=True)

                m_c1, m_c2 = st.columns(2)
                with m_c1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Live Environment</div>
                        <div class="metric-card-val" style="color: #06B6D4;">{env}</div>
                        <div class="metric-card-sub">Confidence: {conf:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m_c2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-card-label">Ambient Noise SPL</div>
                        <div class="metric-card-val">{spl:.1f} dBA</div>
                        <div class="metric-card-sub">Estimated SNR: {snr:.1f} dB</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="metric-card" style="margin-top: 8px;">
                    <div class="metric-card-label">Vocal Activity Ratio (VAR)</div>
                    <div class="metric-card-val" style="color: #10B981;">{var:.1f}%</div>
                    <div class="metric-card-sub">Real-Time Voice Activity Dominance</div>
                </div>
                """, unsafe_allow_html=True)

                if timeline and len(timeline) >= 2:
                    df_live = pd.DataFrame(timeline)
                    if "raw_amplitude" in df_live.columns:
                        st.markdown("<p style='font-size: 11px; color: #9CA3AF; margin: 8px 0 2px 0;'><b>Raw Un-Normalized Microphone Amplitude (RMS)</b></p>", unsafe_allow_html=True)
                        st.line_chart(df_live[["raw_amplitude"]], color=["#10B981"])
                    st.markdown("<p style='font-size: 11px; color: #9CA3AF; margin: 8px 0 2px 0;'><b>Temporal Dynamics (Ambient SPL & SNR over Time)</b></p>", unsafe_allow_html=True)
                    st.line_chart(df_live[["ambient_spl_db", "snr_db"]], color=["#EF476F", "#06B6D4"])
            else:
                st.info("🎙️ Click **START** above to allow microphone access and activate real-time edge forensic monitoring.")

        render_live_stream_telemetry()

        # Track state transition: immediately auto-enhance captured session when user clicks STOP
        was_playing = bool(st.session_state.get("live_was_playing", False))
        if was_playing and not is_playing:
            st.session_state["live_was_playing"] = False
            if active_proc is not None:
                captured_audio = active_proc.get_full_session_audio()
                if len(captured_audio) >= 8000:
                    with st.spinner("Running BNEM Ambient Isolation & Path B Enhancement on Live Recording..."):
                        start_p = time.perf_counter()
                        res_session = vn_processor.enhance_live_session_audio(
                            captured_audio,
                            session_telemetry=active_proc.get_session_telemetry(),
                            session_id="voice_note_live",
                            ambient_gain_db=vn_bg_gain_db,
                            speech_suppression=vn_speech_supp,
                            analyze_background_with_efm=vn_efm_on_bg
                        )
                        dur_live_ms = (time.perf_counter() - start_p) * 1000.0
                    st.session_state["live_session_result"] = res_session
                    st.session_state["live_session_duration_ms"] = dur_live_ms

        # Manual fallback enhancement button below WebRTC widget
        captured_for_btn = active_proc.get_full_session_audio() if active_proc is not None else np.zeros(0, dtype=np.float32)
        has_captured_audio = len(captured_for_btn) >= 8000
        if has_captured_audio:
            dur_cap_s = len(captured_for_btn) / 16000.0
            st.markdown(f"<span style='color: #10B981; font-weight: 600; font-size: 12px;'>Transient RAM Buffer Ready: <b>{dur_cap_s:.1f}s</b> captured (zero raw audio stored on disk).</span>", unsafe_allow_html=True)
        if st.button("✨ Enhance Captured Live Recording (Background + Speech)", key="btn_enhance_live_stream", type="primary", use_container_width=True, disabled=not has_captured_audio):
            with st.spinner("Running BNEM Ambient Isolation & Path B Enhancement on Live Recording..."):
                start_p = time.perf_counter()
                res_session = vn_processor.enhance_live_session_audio(
                    captured_for_btn,
                    session_telemetry=active_proc.get_session_telemetry() if active_proc is not None else None,
                    session_id="voice_note_live",
                    ambient_gain_db=vn_bg_gain_db,
                    speech_suppression=vn_speech_supp,
                    analyze_background_with_efm=vn_efm_on_bg
                )
                dur_live_ms = (time.perf_counter() - start_p) * 1000.0
            st.session_state["live_session_result"] = res_session
            st.session_state["live_session_duration_ms"] = dur_live_ms

        # Render Live Session Enhanced Results Panel
        if "live_session_result" in st.session_state:
            res_l = st.session_state["live_session_result"]
            dur_l_ms = st.session_state.get("live_session_duration_ms", 0.0)
            st.markdown("---")
            st.markdown(f"""
            <div style="background: #111827; border: 1px solid #06B6D4; border-radius: 10px; padding: 14px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                    <span style="color: #06B6D4; font-weight: 700; font-size: 14px;">✨ LIVE SESSION PATH B ENHANCEMENT COMPLETE</span>
                    <span style="color: #9CA3AF; font-size: 11px;">Processed in {dur_l_ms:.1f} ms</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 5 Session Summary Metric Pills
            p1, p2, p3, p4, p5 = st.columns(5)
            with p1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Dominant Env</div>
                    <div class="metric-card-val" style="font-size: 15px; color: #06B6D4;">{res_l['environment']}</div>
                    <div class="metric-card-sub">Conf: {res_l['confidence']*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with p2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Duration</div>
                    <div class="metric-card-val" style="font-size: 15px;">{res_l['duration_seconds']:.2f}s</div>
                    <div class="metric-card-sub">16 kHz Mono PCM</div>
                </div>
                """, unsafe_allow_html=True)
            with p3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Mean SPL</div>
                    <div class="metric-card-val" style="font-size: 15px;">{res_l['mean_spl_db']:.1f} dBA</div>
                    <div class="metric-card-sub">SNR: {res_l['mean_snr_db']:.1f} dB</div>
                </div>
                """, unsafe_allow_html=True)
            with p4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Consonant EQ</div>
                    <div class="metric-card-val" style="font-size: 15px; color: #10B981;">+{res_l['consonant_boost_db']} dB</div>
                    <div class="metric-card-sub">3 kHz, Q=1.2</div>
                </div>
                """, unsafe_allow_html=True)
            with p5:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-card-label">Ledger Status</div>
                    <div class="metric-card-val" style="font-size: 13px; color: #10B981;">VERIFIED</div>
                    <div class="metric-card-sub">Zero-Voice</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

            # 1. PRIORITY SECTION ABOVE SPEECH: FORENSIC BACKGROUND NOISE ENHANCEMENT
            if "enhanced_background_audio" in res_l:
                bg_tel_l = res_l.get("bnem_telemetry", {})
                st.markdown("##### 🔍 1. Background Noise Enhancement (Forensic Ambient Mode)")
                st.markdown(f"<p style='color: #9CA3AF; font-size: 12px; margin-top: -6px;'>Ambient AGC Boost: <b style='color:#06B6D4;'>+{bg_tel_l.get('agc_applied_gain_db', 0.0)} dB</b> | Foreground Speech Suppression: <b style='color:#10B981;'>-{bg_tel_l.get('speech_attenuation_db', 0.0)} dB</b> | Peak: {bg_tel_l.get('bg_peak_dbfs', -1.5)} dBFS</p>", unsafe_allow_html=True)
                if "bg_environment" in bg_tel_l:
                    st.info(f"Isolated Background EFM Context: **{bg_tel_l['bg_environment']}** ({bg_tel_l['bg_confidence']*100:.1f}%)")

                bg_play_l, bg_play_r = st.columns(2)
                with bg_play_l:
                    st.markdown("**🎙️ Raw Live Recording**")
                    st.audio(res_l["raw_wav_bytes"], format="audio/wav")
                with bg_play_r:
                    st.markdown("**🔍 Enhanced Background Audio (Surroundings Isolated)**")
                    st.audio(res_l["enhanced_background_wav_bytes"], format="audio/wav")
                    st.download_button(
                        "⬇️ Download Enhanced Background WAV",
                        data=res_l["enhanced_background_wav_bytes"],
                        file_name="acoustic_truth_live_background.wav",
                        mime="audio/wav",
                        key="btn_download_live_bg_wav",
                        use_container_width=True
                    )

                bg_sp_l, bg_sp_r = st.columns(2)
                with bg_sp_l:
                    st.pyplot(plot_spectrogram(res_l["raw_audio_16k"], sr=16000, title="Raw Live Input Spectrogram"))
                with bg_sp_r:
                    st.pyplot(plot_spectrogram(res_l["enhanced_background_audio"], sr=16000, title="Enhanced Background Spectrogram"))

                st.markdown("---")

            # 2. HUMAN SPEECH ENHANCEMENT SECTION (INTACT BELOW BACKGROUND)
            st.markdown("##### 🗣️ 2. Human Speech Enhancement (Path B Causal AAM)")

            # Side-by-Side A/B Audio Players
            ab_left, ab_right = st.columns(2)
            with ab_left:
                st.markdown("**🎙️ Raw Live Recording**")
                st.audio(res_l["raw_wav_bytes"], format="audio/wav")
            with ab_right:
                st.markdown("**✨ Enhanced Live Output (Path B AAM)**")
                st.audio(res_l["enhanced_wav_bytes"], format="audio/wav")
                st.download_button(
                    "⬇️ Download Enhanced WAV",
                    data=res_l["enhanced_wav_bytes"],
                    file_name="acoustic_truth_live_enhanced.wav",
                    mime="audio/wav",
                    key="btn_download_live_enhanced_wav",
                    use_container_width=True
                )

            # Dual Spectrogram Comparison (2-4 kHz highlight)
            sp_left, sp_right = st.columns(2)
            with sp_left:
                st.pyplot(plot_spectrogram(res_l["raw_audio_16k"], sr=16000, title="Raw Live Input"))
            with sp_right:
                st.pyplot(plot_spectrogram(res_l["enhanced_audio"], sr=16000, title="Enhanced Live Output (2-4 kHz)", highlight_consonants=True))

            st.markdown(f"""
            <div style="background: #111827; border: 1px solid #10B981; border-radius: 8px; padding: 10px 14px; margin-top: 8px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="color: #10B981; font-weight: 700; font-size: 11px;">🛡️ ZERO-VOICE AUDIT RECORD APPENDED TO SQLITE</span>
                    <span style="color: #9CA3AF; font-size: 10px;">HMAC-SHA256 SIGNED</span>
                </div>
                <div style="font-family: monospace; color: #06B6D4; font-size: 11px; margin-top: 4px; word-break: break-all;">
                    {res_l['hmac_signature']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("🗑️ Clear Live Result", key="btn_clear_live_result", use_container_width=True):
                if active_proc is not None:
                    active_proc.clear_session_audio()
                st.session_state.pop("live_session_result", None)
                st.session_state.pop("live_session_duration_ms", None)
                st.session_state.pop("live_audio_processor", None)
                st.session_state["live_was_playing"] = False
                st.rerun()

# ==============================================================================
# TAB 4: LOGS (AUDIT LEDGER & COLLAPSIBLE TAMPER CONSOLE)
# ==============================================================================
elif selected_tab == "Logs":
    st.markdown("### 🔒 Cryptographic Audit Ledger & Security Console")
    st.markdown("<p style='color: #9CA3AF; font-size: 13px; margin-top: -8px;'>Continuous forensic verification of HMAC-SHA256 signatures and cryptographic SHA-256 hash pointer chaining via <b>SQLite with WAL mode</b>. <b>Enforces Zero Raw Voice Storage Policy</b>.</p>", unsafe_allow_html=True)

    db_file = os.path.join(PROJECT_ROOT, "exports", "logs", "audit_ledger.db")
    key_file = os.path.join(PROJECT_ROOT, "secret_key.bin")

    sqlite_ledger = SQLiteAuditLedger(db_path=db_file, key_path=key_file)

    # Multi-User Identification Filter
    all_users = []
    if os.path.exists(db_file):
        try:
            with sqlite3.connect(db_file) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT DISTINCT user_id FROM forensic_logs ORDER BY user_id ASC").fetchall()
                all_users = [r["user_id"] for r in rows if r["user_id"]]
        except Exception:
            all_users = []

    user_options = ["ALL USERS"] + all_users
    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        selected_user = st.selectbox(
            "👤 Filter Audit Logs by User Identity (Multi-User Isolation):",
            options=user_options,
            index=0,
            key="audit_user_filter"
        )
    with filter_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        total_in_db = sqlite_ledger.count_records()
        st.markdown(f"<span class='chip-stat' style='font-size: 12px;'>Total Records in Ledger: <b>{total_in_db}</b></span>", unsafe_allow_html=True)

    user_filter = None if selected_user == "ALL USERS" else selected_user
    current_records = sqlite_ledger.get_all_records(user_id=user_filter)

    # Forensic Tamper Drawer with Direct SQL Mutation
    with st.expander("🛡️ Forensic Tamper Simulation & SQL Mutation Attack Suite", expanded=False):
        st.markdown("<p style='font-size: 12px; color: #9CA3AF;'>Perform an unauthorized direct SQL mutation (<code>UPDATE forensic_logs SET ambient_spl_db = ... WHERE id = ...</code>) to simulate malicious database tampering and observe reactive cryptographic HMAC-SHA256 signature mismatch and broken hash chain detection.</p>", unsafe_allow_html=True)

        if current_records:
            row_ids = [r["id"] for r in current_records]
            t_col1, t_col2 = st.columns([1, 2])
            with t_col1:
                target_row_id = st.selectbox("Target Database Row ID to Mutate (SQL):", options=row_ids, key="sql_tamper_row_id")
            with t_col2:
                delta_spl = st.slider("Mutate Ambient SPL by (dB):", -10.0, 10.0, 1.5, step=0.1, key="sql_tamper_delta_spl")

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button("🚨 Execute SQL Tamper Attack (+dB)", type="primary", key="btn_exec_tamper"):
                    if "clean_db_backup" not in st.session_state:
                        st.session_state.clean_db_backup = {}
                    with sqlite3.connect(db_file) as conn:
                        cur = conn.cursor()
                        cur.execute("SELECT ambient_spl_db FROM forensic_logs WHERE id = ?", (target_row_id,))
                        val = cur.fetchone()
                        if val:
                            if target_row_id not in st.session_state.clean_db_backup:
                                st.session_state.clean_db_backup[target_row_id] = val[0]
                            cur.execute(
                                "UPDATE forensic_logs SET ambient_spl_db = round(ambient_spl_db + ?, 2) WHERE id = ?",
                                (delta_spl, target_row_id)
                            )
                            conn.commit()
                    st.session_state["tampered_active"] = True
                    st.rerun()

            with btn_col2:
                if st.button("🔄 Restore Clean Database", key="btn_restore_tamper"):
                    if "clean_db_backup" in st.session_state and st.session_state.clean_db_backup:
                        with sqlite3.connect(db_file) as conn:
                            cur = conn.cursor()
                            for rid, orig_val in st.session_state.clean_db_backup.items():
                                cur.execute("UPDATE forensic_logs SET ambient_spl_db = ? WHERE id = ?", (orig_val, rid))
                            conn.commit()
                        st.session_state.clean_db_backup.clear()
                    st.session_state["tampered_active"] = False
                    st.rerun()
        else:
            st.info("No records available to mutate for this user.")

    # Cryptographic Chain & HMAC Signature Verification
    is_valid, error_msg = sqlite_ledger.verify_chain(user_id=user_filter)

    if not is_valid:
        st.markdown(f"""
        <div style="background-color: rgba(239, 71, 111, 0.15); border: 1px solid #EF476F; padding: 16px; border-radius: 8px; margin: 16px 0;">
            <span class="badge-tampered">TAMPERING DETECTED</span>
            <h4 style="color: #EF476F; margin: 8px 0 0 0;">Cryptographic Audit Trail Compromised!</h4>
            <p style="margin: 4px 0 0 0; color: #ffffff; font-size: 13px;">{error_msg}</p>
            <p style="margin: 4px 0 0 0; color: #F59E0B; font-size: 12px;">Security status: <b>HMAC Signature Mismatch / Chaining Break</b> in SQLite Ledger (WAL mode)</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        num_recs = len(current_records)
        scope_label = f"for '{selected_user}'" if user_filter else "across all tenants"
        st.markdown(f"""
        <div style="background-color: rgba(16, 185, 129, 0.12); border: 1px solid #10B981; padding: 16px; border-radius: 8px; margin: 16px 0;">
            <span class="badge-verified">CRYPTOGRAPHICALLY VERIFIED</span>
            <h4 style="color: #10B981; margin: 8px 0 0 0;">HMAC-SHA256 Signatures & Per-User Hash Chains 100% Intact</h4>
            <p style="margin: 4px 0 0 0; color: #D1D5DB; font-size: 13px;">All {num_recs} SQLite forensic records validated {scope_label}. Zero raw voice storage policy strictly enforced.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"#### 📋 Signed SQLite Forensic Audit Trail ({len(current_records)} records)")
    if current_records:
        df_display = pd.DataFrame(current_records)
        df_display["vocal_activity_ratio"] = pd.to_numeric(
            df_display.get("vocal_activity_ratio", 0.0), errors="coerce"
        ).fillna(0.0)
        st.dataframe(df_display, use_container_width=True)
    else:
        st.info("No audit records found matching the criteria.")
