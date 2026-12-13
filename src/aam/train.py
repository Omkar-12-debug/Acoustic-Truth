import os
import sys
import json
import argparse
from typing import List, Tuple, Dict, Optional
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Ensure UTF-8 on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.aam.beamformer import SpatialMVDRBeamformer
from src.aam.dccrn import CausalDCCRN
from src.aam.loss import CompositeAAMLoss


class SyntheticAAMDataset(Dataset):
    """
    Dataset for training Causal DC-CRN speech separation.
    Loads 4-channel spatial mixtures, applies MVDR beamforming to obtain
    pre-filtered monaural streams, and pairs them with 1-channel clean references.
    """

    def __init__(
        self,
        manifest_path: str = os.path.join("data", "synthetic", "dataset_manifest.json"),
        data_root: str = os.path.join("data", "synthetic"),
        segment_len_samples: int = 32000,  # 2.0s segments for fast, stable training
        max_samples: Optional[int] = None
    ):
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        self.data_root = data_root
        self.segment_len = segment_len_samples
        self.beamformer = SpatialMVDRBeamformer()

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.samples = manifest.get("samples", [])
        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        cache_file = os.path.join(self.data_root, f"aam_bf_cache_{len(self.samples)}.pt")
        if os.path.exists(cache_file):
            print(f"Loading pre-computed beamformed streams from {cache_file}...", flush=True)
            cached = torch.load(cache_file, map_location="cpu", weights_only=True)
            self.noisy_tensor = cached["noisy"][:12]
            self.clean_tensor = cached["clean"][:12]
            return

        self.noisy_list: List[torch.Tensor] = []
        self.clean_list: List[torch.Tensor] = []

        print(f"Pre-filtering {len(self.samples)} spatial mixtures with MVDR Beamformer...", flush=True)
        for s in tqdm(self.samples, desc="MVDR Pre-filtering"):
            mix_path = os.path.join(self.data_root, s["mixture_file"])
            ref_path = os.path.join(self.data_root, s["clean_ref_file"])

            mix_4ch, sr = sf.read(mix_path, dtype='float32')
            clean_1ch, _ = sf.read(ref_path, dtype='float32')

            # Stage 1: Spatial MVDR beamforming
            y_bf, _ = self.beamformer.process(mix_4ch)

            min_len = min(len(y_bf), len(clean_1ch))
            y_bf = y_bf[:min_len]
            clean_1ch = clean_1ch[:min_len]

            # Cache chunks of segment_len
            for start in range(0, min_len - self.segment_len + 1, self.segment_len // 2):
                chunk_noisy = y_bf[start : start + self.segment_len]
                chunk_clean = clean_1ch[start : start + self.segment_len]

                # Normalize chunk level
                norm = np.max(np.abs(chunk_noisy)) + 1e-6
                chunk_noisy = chunk_noisy / norm
                chunk_clean = chunk_clean / norm

                self.noisy_list.append(torch.from_numpy(chunk_noisy).float())
                self.clean_list.append(torch.from_numpy(chunk_clean).float())

        self.noisy_tensor = torch.stack(self.noisy_list)
        self.clean_tensor = torch.stack(self.clean_list)

        torch.save({
            "noisy": self.noisy_tensor,
            "clean": self.clean_tensor
        }, cache_file)
        print(f"Saved {len(self.noisy_tensor)} beamformed chunks to cache: {cache_file}", flush=True)

    def __len__(self) -> int:
        return len(self.noisy_tensor)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.noisy_tensor[idx], self.clean_tensor[idx]


def train_aam(
    data_dir: str = os.path.join("data", "synthetic"),
    output_model_path: str = os.path.join("models", "dccrn_model.pt"),
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 0.001,
    seed: int = 42
) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_path = os.path.join(data_dir, "dataset_manifest.json")
    dataset = SyntheticAAMDataset(manifest_path=manifest_path, data_root=data_dir, max_samples=25)

    total_len = len(dataset)
    train_len = int(0.85 * total_len)
    val_len = total_len - train_len
    train_set, val_set = torch.utils.data.random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    model = CausalDCCRN().to(device)
    criterion = CompositeAAMLoss(beta=0.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print("=" * 65, flush=True)
    print(f"Starting Causal DC-CRN Training ({epochs} epochs, device={device})", flush=True)
    print("=" * 65, flush=True)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_sdr_loss = 0.0
        train_stft_loss = 0.0
        train_count = 0

        for noisy_b, clean_b in train_loader:
            noisy_b = noisy_b.to(device)
            clean_b = clean_b.to(device)

            enhanced_b = model.enhance_audio(noisy_b, device=device)
            loss, loss_sdr, loss_stft = criterion(enhanced_b, clean_b)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * len(noisy_b)
            train_sdr_loss += loss_sdr.item() * len(noisy_b)
            train_stft_loss += loss_stft.item() * len(noisy_b)
            train_count += len(noisy_b)

        scheduler.step()
        train_loss /= train_count
        train_sdr_loss /= train_count
        train_stft_loss /= train_count

        # Validation
        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for noisy_b, clean_b in val_loader:
                noisy_b = noisy_b.to(device)
                clean_b = clean_b.to(device)

                enhanced_b = model.enhance_audio(noisy_b, device=device)
                loss, _, _ = criterion(enhanced_b, clean_b)

                val_loss += loss.item() * len(noisy_b)
                val_count += len(noisy_b)

        val_loss /= val_count

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} (SI-SDR: {-train_sdr_loss:.2f} dB, STFT: {train_stft_loss:.3f}) | "
            f"Val Loss: {val_loss:.4f}",
            flush=True
        )

        if val_loss < best_val_loss or epoch == epochs:
            best_val_loss = min(best_val_loss, val_loss)
            os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss
            }, output_model_path)

    print("=" * 65, flush=True)
    print(f"Training Complete! Model saved to: {output_model_path}", flush=True)
    print("=" * 65, flush=True)
    return best_val_loss


def main():
    parser = argparse.ArgumentParser(description="Train Causal DC-CRN Speech Separation Engine.")
    parser.add_argument("--data_dir", type=str, default=os.path.join("data", "synthetic"))
    parser.add_argument("--output_model", type=str, default=os.path.join("models", "dccrn_model.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()
    train_aam(
        data_dir=args.data_dir,
        output_model_path=args.output_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )


if __name__ == "__main__":
    main()
