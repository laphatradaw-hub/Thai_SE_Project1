"""
mix_noise.py

Step 3 of the Term 1 pipeline: mixes clean speech (Common Voice Thai
manifest) with DEMAND noise at controlled SNR levels, to build a simulated
noisy/clean paired dataset for zero-shot SE evaluation.

For each clean clip:
    - Randomly picks a noise environment (from the DEMAND folders you downloaded)
    - Randomly picks a target SNR from --snr_levels
    - Scales the noise so the mixed signal hits that target SNR
    - Saves the noisy wav, and verifies the *actual* SNR achieved

Usage (Colab):
    !pip install soundfile numpy tqdm --quiet

    !python mix_noise.py \
        --clean_manifest /content/drive/MyDrive/thai_se/data/common_voice_th_16k/manifest.csv \
        --demand_dir /content/drive/MyDrive/thai_se/data/demand_16k \
        --outdir /content/drive/MyDrive/thai_se/data/simulated_noisy_16k \
        --snr_levels 0,5,10,15 \
        --limit 200 \
        --seed 42
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2) + 1e-12))


def load_noise_files(demand_dir: Path):
    """Map env_name -> list of single-channel wav files (one per mic) found under demand_dir/<env>/."""
    env_files = {}
    for env_dir in sorted(p for p in demand_dir.iterdir() if p.is_dir()):
        wavs = sorted(env_dir.rglob("*.wav"))
        if wavs:
            env_files[env_dir.name] = wavs
    return env_files


def get_noise_segment(noise_audio: np.ndarray, num_samples: int, rng: random.Random):
    """Return a num_samples-long chunk of noise, looping if the noise file is shorter."""
    if len(noise_audio) >= num_samples:
        start = rng.randint(0, len(noise_audio) - num_samples)
        return noise_audio[start:start + num_samples]
    # loop noise to cover the required length
    reps = int(np.ceil(num_samples / len(noise_audio)))
    looped = np.tile(noise_audio, reps)
    start = rng.randint(0, len(looped) - num_samples)
    return looped[start:start + num_samples]


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale noise so that mixing with clean achieves the target SNR (dB), then mix."""
    clean_rms = rms(clean)
    noise_rms = rms(noise)
    if noise_rms == 0:
        return clean  # silent noise clip, nothing to mix

    target_noise_rms = clean_rms / (10 ** (snr_db / 20))
    scaled_noise = noise * (target_noise_rms / noise_rms)
    mixed = clean + scaled_noise

    # prevent clipping
    peak = np.max(np.abs(mixed))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed


def measured_snr_db(clean: np.ndarray, mixed: np.ndarray) -> float:
    """Estimate the actual SNR achieved: treat (mixed - clean) as the noise component."""
    noise_est = mixed - clean
    clean_rms = rms(clean)
    noise_rms = rms(noise_est)
    if noise_rms == 0:
        return float("inf")
    return 20 * np.log10(clean_rms / noise_rms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean_manifest", required=True, type=Path)
    parser.add_argument("--demand_dir", required=True, type=Path,
                         help="Folder containing DEMAND environment subfolders (from download_demand.py)")
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--snr_levels", default="0,5,10,15",
                         help="Comma-separated target SNR levels in dB")
    parser.add_argument("--limit", type=int, default=None,
                         help="Optional: only process the first N clean clips (for a quick test run)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    snr_levels = [float(x) for x in args.snr_levels.split(",")]

    print(f"[1/4] Loading DEMAND noise files from {args.demand_dir}")
    env_files = load_noise_files(args.demand_dir)
    if not env_files:
        raise FileNotFoundError(
            f"No environment folders with .wav files found under {args.demand_dir}. "
            "Did download_demand.py finish extracting?"
        )
    envs = list(env_files.keys())
    print(f"      {len(envs)} environments available: {envs}")

    print(f"[2/4] Reading clean manifest -> {args.clean_manifest}")
    with open(args.clean_manifest, encoding="utf-8") as f:
        clean_rows = list(csv.DictReader(f))
    if args.limit:
        clean_rows = clean_rows[: args.limit]
    print(f"      {len(clean_rows)} clean clips to process")

    noisy_dir = args.outdir / "wav16k_noisy"
    noisy_dir.mkdir(parents=True, exist_ok=True)

    print(f"[3/4] Mixing at SNR levels {snr_levels} dB")
    manifest_rows = []
    failed = []

    for row in tqdm(clean_rows, desc="Mixing"):
        clean_path = Path(row["wav_path"])
        try:
            clean_audio, sr = sf.read(str(clean_path), dtype="float32")
        except Exception as e:
            failed.append((str(clean_path), f"unreadable clean file: {e}"))
            continue

        env = rng.choice(envs)
        noise_file = rng.choice(env_files[env])
        try:
            noise_audio, noise_sr = sf.read(str(noise_file), dtype="float32")
        except Exception as e:
            failed.append((str(clean_path), f"unreadable noise file {noise_file}: {e}"))
            continue

        if noise_sr != sr:
            failed.append((str(clean_path), f"sample rate mismatch: clean {sr} vs noise {noise_sr}"))
            continue

        target_snr = rng.choice(snr_levels)
        noise_seg = get_noise_segment(noise_audio, len(clean_audio), rng)
        mixed = mix_at_snr(clean_audio, noise_seg, target_snr)
        actual_snr = measured_snr_db(clean_audio, mixed)

        noisy_name = clean_path.stem + f"_snr{int(target_snr)}_{env}.wav"
        noisy_path = noisy_dir / noisy_name
        sf.write(str(noisy_path), mixed, sr, subtype="PCM_16")

        manifest_rows.append({
            "clean_path": str(clean_path),
            "noisy_path": str(noisy_path),
            "transcript": row.get("transcript", ""),
            "speaker_id": row.get("speaker_id", ""),
            "noise_env": env,
            "target_snr_db": target_snr,
            "measured_snr_db": round(actual_snr, 2),
            "duration_sec": row.get("duration_sec", ""),
        })

    print(f"      Mixed OK: {len(manifest_rows)}   Failed: {len(failed)}")

    manifest_csv = args.outdir / "manifest.csv"
    print(f"[4/4] Writing manifest -> {manifest_csv}")
    fieldnames = ["clean_path", "noisy_path", "transcript", "speaker_id",
                  "noise_env", "target_snr_db", "measured_snr_db", "duration_sec"]
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    if failed:
        failed_csv = args.outdir / "failed_mixes.csv"
        with open(failed_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["clean_path", "reason"])
            writer.writerows(failed)
        print(f"      Logged {len(failed)} failures -> {failed_csv}")

    # quick sanity summary: how close were we to the target SNR on average?
    if manifest_rows:
        diffs = [abs(r["measured_snr_db"] - r["target_snr_db"]) for r in manifest_rows
                  if np.isfinite(r["measured_snr_db"])]
        if diffs:
            print(f"\nAverage |measured - target| SNR error: {np.mean(diffs):.2f} dB")

    print(f"\nDone. {len(manifest_rows)} noisy wav files ready at {noisy_dir}")
    print(f"Manifest: {manifest_csv}")


if __name__ == "__main__":
    main()
