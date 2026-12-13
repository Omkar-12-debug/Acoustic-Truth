import os
import io
import sys
import csv
import soundfile as sf
import librosa
from datasets import load_dataset, Audio
from tqdm import tqdm

# Ensure UTF-8 output on Windows consoles
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Target directory matching your workspace structure
TARGET_DIR = os.path.join("data", "indic_clean_hindi")
os.makedirs(TARGET_DIR, exist_ok=True)

TARGET_SAMPLE_RATE = 16000  # Standard 16 kHz for Acoustic Truth pipeline
TARGET_TOTAL_CLIPS = 300   # ~25-30 minutes of speech (approx. 120-150 MB total)
GENDER_LIMIT_EACH = TARGET_TOTAL_CLIPS // 2  # 150 male, 150 female

# Shard URLs for SPRINGLab/IndicTTS-Hindi on Hugging Face:
# Shards 00000-00004 contain female speakers (gender=0)
# Shards 00005-00009 contain male speakers (gender=1)
FEMALE_SHARDS = [
    f"https://huggingface.co/datasets/SPRINGLab/IndicTTS-Hindi/resolve/main/data/train-{i:05d}-of-00010.parquet"
    for i in range(0, 5)
]
MALE_SHARDS = [
    f"https://huggingface.co/datasets/SPRINGLab/IndicTTS-Hindi/resolve/main/data/train-{i:05d}-of-00010.parquet"
    for i in range(5, 10)
]

print("=" * 65)
print("Connecting to SPRINGLab/IndicTTS-Hindi in fast streaming mode...")
print(f"Target destination: {TARGET_DIR}")
print(f"Target sample rate: {TARGET_SAMPLE_RATE} Hz")
print(f"Target quota:       {GENDER_LIMIT_EACH} female + {GENDER_LIMIT_EACH} male = {TARGET_TOTAL_CLIPS} clips")
print("=" * 65)

metadata_records = []

def extract_gender_clips(shard_urls, target_count, prefix, expected_gender_label, progress_desc):
    """
    Streams audio clips for a specific gender, resamples to 16 kHz,
    and writes uncompressed 16-bit PCM WAV files and metadata.
    """
    saved_count = 0
    pbar = tqdm(total=target_count, desc=progress_desc)

    for shard_url in shard_urls:
        if saved_count >= target_count:
            break

        # Cast audio with decode=False to stream raw bytes without heavy torchcodec dependency
        ds = load_dataset(
            "parquet",
            data_files={"train": shard_url},
            split="train",
            streaming=True
        ).cast_column("audio", Audio(decode=False))

        for sample in ds:
            gender_val = sample.get("gender")
            # In SPRINGLab/IndicTTS-Hindi: 0 = female, 1 = male
            is_match = (gender_val == expected_gender_label) or (
                str(expected_gender_label).lower() in str(gender_val).lower()
            )
            if not is_match:
                continue

            saved_count += 1
            filename = f"{prefix}_{saved_count:04d}.wav"
            output_path = os.path.join(TARGET_DIR, filename)

            # Decode audio from in-memory bytes
            audio_bytes = sample["audio"]["bytes"]
            audio_data, orig_sr = sf.read(io.BytesIO(audio_bytes))

            # Resample to 16 kHz if necessary
            if orig_sr != TARGET_SAMPLE_RATE:
                audio_resampled = librosa.resample(
                    y=audio_data,
                    orig_sr=orig_sr,
                    target_sr=TARGET_SAMPLE_RATE
                )
            else:
                audio_resampled = audio_data

            # Save as uncompressed 16-bit PCM WAV
            sf.write(output_path, audio_resampled, TARGET_SAMPLE_RATE, subtype='PCM_16')

            duration_sec = round(len(audio_resampled) / TARGET_SAMPLE_RATE, 2)
            transcription = sample.get("text", "")

            metadata_records.append({
                "filename": filename,
                "gender": "female" if expected_gender_label == 0 else "male",
                "duration_seconds": duration_sec,
                "sampling_rate": TARGET_SAMPLE_RATE,
                "transcription": transcription
            })

            pbar.update(1)
            if saved_count >= target_count:
                break

    pbar.close()
    return saved_count

# 1. Fetch female clips
female_saved = extract_gender_clips(
    shard_urls=FEMALE_SHARDS,
    target_count=GENDER_LIMIT_EACH,
    prefix="hi_female",
    expected_gender_label=0,
    progress_desc="Fetching & Resampling Female Clips"
)

# 2. Fetch male clips
male_saved = extract_gender_clips(
    shard_urls=MALE_SHARDS,
    target_count=GENDER_LIMIT_EACH,
    prefix="hi_male",
    expected_gender_label=1,
    progress_desc="Fetching & Resampling Male Clips"
)

# 3. Save metadata.csv for the custom dataset
metadata_path = os.path.join(TARGET_DIR, "metadata.csv")
with open(metadata_path, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["filename", "gender", "duration_seconds", "sampling_rate", "transcription"]
    )
    writer.writeheader()
    writer.writerows(metadata_records)

print("\n" + "=" * 65)
print("Indic clean speech custom dataset extraction complete:")
print(f" - Female clips saved: {female_saved}")
print(f" - Male clips saved:   {male_saved}")
print(f" - Total clips saved:  {female_saved + male_saved}")
print(f" - Output folder:      {TARGET_DIR}")
print(f" - Dataset metadata:   {metadata_path}")
print("=" * 65)