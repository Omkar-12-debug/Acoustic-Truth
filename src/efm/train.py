import os
import sys
import json
import argparse
from typing import Tuple, List, Dict
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Ensure UTF-8 output on Windows consoles
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.efm.features import AudioFeatureExtractor
from src.efm.model import LightweightEFMClassifier, SCENE_CLASSES


class SyntheticAcousticDataset(Dataset):
    """
    Loads and caches log-Mel spectrograms from the 4-channel spatial synthetic dataset.
    Supports train (channels 0, 1, 2) and val (unseen spatial channel 3) splits.
    """

    def __init__(
        self,
        manifest_path: str = os.path.join("data", "synthetic", "dataset_manifest.json"),
        data_root: str = os.path.join("data", "synthetic"),
        split: str = "train",
        extractor: AudioFeatureExtractor = None
    ):
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        self.data_root = data_root
        self.split = split
        self.class_to_idx = {c: i for i, c in enumerate(SCENE_CLASSES)}
        self.extractor = extractor or AudioFeatureExtractor()

        cache_file = os.path.join(self.data_root, f"spatial_features_cache_{split}.pt")
        if os.path.exists(cache_file):
            cached = torch.load(cache_file, map_location="cpu", weights_only=True)
            self.features_tensor = cached["features"]
            self.labels_tensor = cached["labels"]
            print(f"Loaded {len(self.labels_tensor)} cached {split} spatial features from {cache_file}", flush=True)
            return

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.samples = manifest.get("samples", [])
        features: List[torch.Tensor] = []
        labels: List[int] = []

        # Determine channels based on split
        if split == "train":
            channels = [0, 1, 2]
        elif split == "val":
            channels = [3]
        else:
            channels = [0, 1, 2, 3]

        print(f"Extracting spatial log-Mel features for split='{split}' ({len(self.samples)} recordings, channels={channels})...", flush=True)
        for s in tqdm(self.samples, desc=f"Extracting {split} spatial features"):
            mix_path = os.path.join(self.data_root, s["mixture_file"])
            audio, sr = sf.read(mix_path, dtype='float32')

            ref_audio = None
            if "clean_ref_file" in s:
                ref_path = os.path.join(self.data_root, s["clean_ref_file"])
                if os.path.exists(ref_path):
                    ref_audio, _ = sf.read(ref_path, dtype='float32')

            label = self.class_to_idx[s["environment"]]

            for ch in channels:
                ch_idx = ch if (audio.ndim > 1 and ch < audio.shape[1]) else 0
                ch_signal = audio[:, ch_idx] if audio.ndim > 1 else audio
                # Real-world audio ingestion and inference processes the true mixture (speech + ambient)
                waveform = torch.from_numpy(ch_signal).float()
                log_mel = self.extractor.extract_log_mel(waveform)  # (1, 1, 128, T)
                features.append(log_mel.squeeze(0))                # (1, 128, T)
                labels.append(label)

        self.features_tensor = torch.stack(features)
        self.labels_tensor = torch.tensor(labels, dtype=torch.long)

        # Cache for ultra-fast reloading
        torch.save({
            "features": self.features_tensor,
            "labels": self.labels_tensor
        }, cache_file)
        print(f"Saved {len(self.labels_tensor)} extracted features to cache: {cache_file}", flush=True)

    def __len__(self) -> int:
        return len(self.labels_tensor)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features_tensor[idx], self.labels_tensor[idx]


def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.2
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Mixup data augmentation."""
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
        lam = max(lam, 1.0 - lam)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(
    criterion: nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float
) -> torch.Tensor:
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


def train_efm(
    data_dir: str = os.path.join("data", "synthetic"),
    output_model_path: str = os.path.join("models", "efm_classifier.pt"),
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.003,
    alpha: float = 0.2,
    seed: int = 42
) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_path = os.path.join(data_dir, "dataset_manifest.json")
    train_dataset = SyntheticAcousticDataset(manifest_path=manifest_path, data_root=data_dir, split="train")
    val_dataset = SyntheticAcousticDataset(manifest_path=manifest_path, data_root=data_dir, split="val")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = LightweightEFMClassifier(num_classes=len(SCENE_CLASSES)).to(device)
    print(f"Model Architecture: Depthwise-Separable CNN")
    print(f"Total Parameters:   {model.count_parameters():,} (< 500,000)")
    print(f"Unquantized Size:   {model.model_size_mb():.3f} MB (< 1.0 MB)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0

    print("=" * 65)
    print(f"Starting EFM Context Classifier Training ({epochs} epochs, Mixup alpha={alpha})")
    print("=" * 65)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            if alpha > 0 and np.random.rand() < 0.4:
                x_mix, y_a, y_b, lam = mixup_data(x_batch, y_batch, alpha=alpha)
                out = model(x_mix)
                loss = mixup_criterion(criterion, out, y_a, y_b, lam)
            else:
                out = model(x_batch)
                loss = criterion(out, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x_batch.size(0)
            preds = torch.argmax(out, dim=1)
            train_correct += (preds == y_batch).sum().item()
            train_total += y_batch.size(0)

        scheduler.step()
        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        class_correct = [0] * len(SCENE_CLASSES)
        class_total = [0] * len(SCENE_CLASSES)

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                out = model(x_batch)
                loss = criterion(out, y_batch)

                val_loss += loss.item() * x_batch.size(0)
                preds = torch.argmax(out, dim=1)
                val_correct += (preds == y_batch).sum().item()
                val_total += y_batch.size(0)

                for p, y in zip(preds.cpu().numpy(), y_batch.cpu().numpy()):
                    if p == y:
                        class_correct[y] += 1
                    class_total[y] += 1

        val_loss /= val_total
        val_acc = val_correct / val_total

        quiet_idx = SCENE_CLASSES.index("QUIET_INDOOR")
        quiet_acc = (class_correct[quiet_idx] / class_total[quiet_idx]) if class_total[quiet_idx] > 0 else 0.0

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.1f}% | "
            f"Quiet Speech Acc: {quiet_acc*100:.1f}%",
            flush=True
        )

        if val_acc > best_val_acc or epoch == epochs:
            best_val_acc = max(best_val_acc, val_acc)
            os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": SCENE_CLASSES,
                "best_val_acc": best_val_acc,
                "epoch": epoch
            }, output_model_path)

    print("=" * 65, flush=True)
    print(f"Training Complete! Best Validation Accuracy: {best_val_acc * 100:.2f}%", flush=True)
    print(f"Model saved to: {output_model_path}", flush=True)
    print("=" * 65, flush=True)

    return best_val_acc


def main():
    parser = argparse.ArgumentParser(description="Train EFM Lightweight Context Classifier.")
    parser.add_argument("--data_dir", type=str, default=os.path.join("data", "synthetic"))
    parser.add_argument("--output_model", type=str, default=os.path.join("models", "efm_classifier.pt"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    train_efm(
        data_dir=args.data_dir,
        output_model_path=args.output_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        alpha=args.alpha,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
