import os
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(OUT_DIR, "fig_architecture.pdf")
PNG_PATH = os.path.join(OUT_DIR, "fig_architecture.png")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]


def draw_architecture():
    fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=300)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Deep Navy Banner
    banner = patches.FancyBboxPatch(
        (1.2, 57.0), 105.6, 3.8,
        boxstyle="round,pad=0.2,rounding_size=0.5",
        linewidth=1.2, edgecolor="#1E3A8A", facecolor="#1E3A8A"
    )
    ax.add_patch(banner)
    ax.text(
        54.0, 58.9,
        "SANATAN KALKI – ACOUSTIC TRUTH: HARDWARE-AGNOSTIC SPLIT-PATH ARCHITECTURE",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="white"
    )

    def box(x, y, w, h, body, title="", ec="#1E3A8A", fc="#FFFFFF",
            tc="#0F172A", bc="#1E293B", lw=1.35, ls="-", fs_t=7.8, fs_b=6.5):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.22,rounding_size=0.65",
            linewidth=lw, linestyle=ls, edgecolor=ec, facecolor=fc
        )
        ax.add_patch(rect)
        if title:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    fontsize=fs_t, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center",
                    fontsize=fs_b, color=bc)
        else:
            ax.text(x + w / 2, y + h / 2, body, ha="center", va="center",
                    fontsize=fs_b, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2, color="#1E293B", label="", lx=0.0, ly=0.0, ls="-", lw=1.3):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0)
        )
        if label:
            ax.text(
                (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                fontsize=6.5, fontweight="bold", color=color, ha="center", va="center",
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none")
            )

    # Path A Container (Teal/Cyan)
    ax.add_patch(patches.Rectangle((24.0, 31.6), 59.5, 23.6, lw=1.35, ls="--", ec="#0891B2", fc="#E0F2FE"))
    ax.text(25.0, 53.7, "PATH A: ENVIRONMENTAL FORENSIC MODULE (EFM – 2.0 s Sliding Window / 1.0 s Hop)",
            fontsize=7.7, fontweight="bold", color="#0E7490", ha="left", va="center")

    # Path B Container (Emerald)
    ax.add_patch(patches.Rectangle((24.0, 1.5), 59.5, 25.4, lw=1.35, ls="--", ec="#059669", fc="#ECFDF5"))
    ax.text(25.0, 25.4, "PATH B: ADAPTIVE AUDIO ENHANCEMENT MODULE (AAM – Causal Real-Time DSP <= 10 ms Target)",
            fontsize=7.7, fontweight="bold", color="#047857", ha="left", va="center")

    # Left Column: Ingestion & Hardware-Agnostic Router
    box(1.2, 34.0, 19.6, 15.0,
        "1-ch: Laptop / Stage / Earpod\n2-4 ch: Dual Pod / ReSpeaker HAT\n16 kHz PCM | Peak Norm (-3 dBFS)\nSTFT (25 ms/10 ms) & 2.0s Buffer",
        title="Hardware-Agnostic Ingestion\n& Rolling Buffer",
        ec="#1E3A8A", fc="#EFF6FF", tc="#1E3A8A", fs_t=7.6, fs_b=6.2)

    box(1.2, 13.8, 19.6, 12.2,
        "Tensor Shape Inspection:\nch == 1 -> MONO (Bypass MVDR)\nch >= 2 -> MULTI-CH (60 deg MVDR)",
        title="Dynamic Channel Router\n(audio_router.py)",
        ec="#D97706", fc="#FEF3C7", tc="#B45309", lw=1.5, fs_t=7.6, fs_b=6.3)

    arrow(11.0, 34.0, 11.0, 26.3, color="#1E3A8A")

    # Path A Internal Blocks
    box(25.4, 41.2, 16.0, 10.3,
        "128-Band Log-Mel\n+ 40-D MFCC (CMVN)\nSpectral Noise Tracking",
        title="Forensic Feature\nExtractor", ec="#0891B2", fc="#FFFFFF", tc="#0E7490")

    box(44.2, 41.2, 17.8, 10.3,
        "DWS-CNN + SE + EEB\n(<500K Params, INT8)\n5 Acoustic Scenes",
        title="EFM Scene Classifier", ec="#0891B2", fc="#FFFFFF", tc="#0E7490")

    box(64.8, 41.2, 17.3, 10.3,
        "STE/SFM Energy VAD\nAmbient SPL & SNR\n60 s Rolling VAR",
        title="Engagement Profiler", ec="#0891B2", fc="#FFFFFF", tc="#0E7490")

    box(46.0, 32.8, 36.1, 5.4,
        "Concurrent SQLite WAL Zero-Voice Audit Ledger (audit_ledger.db)\n"
        "FORBIDDEN_FIELDS Guard | Per-User SHA-256 Chain + HMAC-SHA256",
        ec="#0891B2", fc="#FFFFFF", tc="#0E7490", fs_b=6.3)

    # Routing from Ingestion/Router into Path A & Path B
    ax.plot([20.8, 22.4, 22.4], [22.2, 22.2, 46.3], color="#0891B2", lw=1.3)
    arrow(22.4, 46.3, 25.4, 46.3, color="#0891B2")
    arrow(20.8, 18.9, 25.4, 18.9, color="#059669")

    arrow(41.4, 46.3, 44.2, 46.3, color="#0891B2")
    arrow(62.0, 46.3, 64.8, 46.3, color="#0891B2")
    arrow(73.4, 41.2, 73.4, 38.5, color="#0891B2")
    arrow(53.1, 41.2, 53.1, 38.5, color="#0891B2")

    # Path B Top Row
    box(25.4, 14.2, 16.0, 9.5,
        "60 deg Forward Cone\n(Bypassed if Mono;\nActive if >=2 ch)",
        title="1. Conditional MVDR\nBeamformer", ec="#059669", fc="#FFFFFF", tc="#047857")

    box(44.2, 14.2, 17.8, 9.5,
        "2.0 s OLA Chunking\nCRM Floor alpha >= 0.15\n(INT8 <= 1.5 MB Target)",
        title="2. Causal DC-CRN", ec="#4F46E5", fc="#FFFFFF", tc="#3730A3")

    box(64.8, 14.2, 17.3, 9.5,
        "2D Peak-Tracking\nHigh-Q Biquad (Q >= 8)\nEngine / Siren / Hum",
        title="3. Dynamic Spectral\nNotcher", ec="#059669", fc="#FFFFFF", tc="#047857")

    arrow(41.4, 19.0, 44.2, 19.0, color="#059669")
    arrow(62.0, 19.0, 64.8, 19.0, color="#059669")

    # Path B Bottom Row
    box(25.4, 2.6, 26.8, 8.4,
        "fc = 3.0 kHz (Q = 1.2), 2–4 kHz (+2.5 to +9 dB)\nIndic Retroflex / Aspirate Preservation",
        title="4. Dynamic Consonant Peaking EQ", ec="#059669", fc="#FFFFFF", tc="#047857")

    box(55.4, 2.6, 26.7, 8.4,
        "Lookahead Attack < 5 ms | 60 ms Release\nSoft tanh Ceiling <= -1.0 / -1.5 dBFS",
        title="5. Acoustic Shock Peak Limiter", ec="#059669", fc="#FFFFFF", tc="#047857")

    # Stage 3 -> Stage 4 clean corridor
    ax.plot([73.4, 73.4, 36.0, 36.0], [14.2, 12.6, 12.6, 11.4], color="#059669", lw=1.3)
    arrow(36.0, 12.0, 36.0, 11.3, color="#059669")
    arrow(52.2, 6.8, 55.4, 6.8, color="#059669")

    # Closed-Loop Context Router (Dotted Amber link from Path A -> Path B, ZERO box/text overlap!)
    ax.plot([44.8, 44.8, 42.8, 42.8], [41.2, 39.6, 39.6, 11.3], color="#D97706", lw=1.45, ls=":")
    arrow(42.8, 12.0, 42.8, 11.3, color="#D97706", ls=":", lw=1.45)
    ax.plot([66.2, 66.2, 44.8], [41.2, 39.6, 39.6], color="#D97706", lw=1.45, ls=":")
    ax.plot([42.8, 46.5], [29.3, 29.3], color="#D97706", lw=1.45, ls=":")
    ax.text(
        59.0, 29.3,
        "Closed-Loop Context Router (Scene Prior + Live SNR / SPL Steering)",
        fontsize=6.5, fontweight="bold", color="#B45309", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF3C7", ec="#D97706", lw=0.95)
    )

    # Right Column: WebRTC Dashboard & Enhanced Output
    box(86.2, 30.8, 20.6, 18.8,
        "Continuous Browser Stream\n1.0 s Rolling Telemetry,\nDual Spectrograms,\nMulti-User SQLite Viewer &\nTamper Verification Console",
        title="Real-Time WebRTC\nDashboard & Audit UI",
        ec="#1D4ED8", fc="#EFF6FF", tc="#1E40AF", lw=1.5, fs_t=7.6, fs_b=6.2)

    box(86.2, 4.0, 20.6, 15.2,
        "Intelligibility-Preserved\n16 kHz Enhanced Audio\n(Edge SBC / Headset / VoIP\n<= 10 ms Target Latency)",
        title="Enhanced Audio Output",
        ec="#1E3A8A", fc="#ECFDF5", tc="#047857", lw=1.5, fs_t=7.6, fs_b=6.3)

    arrow(82.1, 35.5, 86.2, 35.5, color="#1D4ED8")
    arrow(82.1, 46.3, 86.2, 43.0, color="#1D4ED8")
    arrow(82.1, 6.8, 86.2, 11.5, color="#059669")
    arrow(96.5, 19.2, 96.5, 30.8, color="#1D4ED8", label="A/B\nAudio", lx=3.0, ly=0.0)

    plt.tight_layout(pad=0.25)
    fig.savefig(PDF_PATH, format="pdf", facecolor="white")
    fig.savefig(PNG_PATH, dpi=300, facecolor="white")
    plt.close(fig)

    with Image.open(PNG_PATH) as im:
        im.convert("RGB").save(PNG_PATH, format="PNG", dpi=(300, 300))
    print(f"Generated {PDF_PATH} and {PNG_PATH}")


if __name__ == "__main__":
    draw_architecture()
