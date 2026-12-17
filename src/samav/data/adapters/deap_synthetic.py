"""Deterministic realistic synthetic DEAP raw fixture generator for dev and CI."""

import csv
import pickle
from pathlib import Path

import numpy as np

from samav.config.schema import DatasetConfig
from samav.errors import DataIngestionError


def generate_synthetic_deap_raw(
    raw_dir: Path,
    dataset_cfg: DatasetConfig,
    *,
    num_subjects: int,
    seed: int = 42,
) -> list[Path]:
    """Write protocol=2 .dat pickles and shuffled participant_ratings.csv into raw_dir."""
    if not (
        dataset_cfg.min_synthetic_subjects <= num_subjects <= dataset_cfg.max_synthetic_subjects
    ):
        msg = (
            f"num_subjects ({num_subjects}) outside "
            f"[{dataset_cfg.min_synthetic_subjects}, {dataset_cfg.max_synthetic_subjects}]"
        )
        raise DataIngestionError(msg)

    raw_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale subject .dat files from prior synthetic runs with more subjects.
    for old_dat in raw_dir.glob("s*.dat"):
        old_dat.unlink()

    rng = np.random.default_rng(seed)
    n_trials = dataset_cfg.expected_trials_per_subject
    n_samples = dataset_cfg.expected_samples_per_trial
    sr = dataset_cfg.sample_rate_hz
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    baseline_end = dataset_cfg.baseline_sec * sr

    # Base stimulus valence/arousal profiles spanning all 4 quadrants + neutral band.
    stim_base_v = np.linspace(2.0, 8.0, n_trials)
    stim_base_a = np.tile(np.array([2.5, 7.5, 5.0, 3.5, 6.5]), n_trials // 5 + 1)[:n_trials]

    raw_channels = 40
    created_dats: list[Path] = []
    csv_rows: list[list[object]] = []

    for subj_num in range(1, num_subjects + 1):
        subject_id = f"s{subj_num:02d}"
        data = np.zeros((n_trials, raw_channels, n_samples), dtype=np.float64)
        labels = np.zeros((n_trials, 4), dtype=np.float64)

        # Deterministic per-subject shuffled Experiment_id order to exercise DEC-11.
        perm = rng.permutation(n_trials) + 1

        for trial_idx in range(n_trials):
            exp_id = int(perm[trial_idx])
            exp_idx = exp_id - 1
            base_v = float(stim_base_v[exp_idx])
            base_a = float(stim_base_a[exp_idx])
            # Inject realistic inter-subject variance (including neutral band & discordance).
            v = float(np.clip(base_v + rng.normal(0.0, 1.4), dataset_cfg.sam_min, dataset_cfg.sam_max))
            a = float(np.clip(base_a + rng.normal(0.0, 1.4), dataset_cfg.sam_min, dataset_cfg.sam_max))
            d = float(np.clip(5.0 + rng.normal(0.0, 1.8), dataset_cfg.sam_min, dataset_cfg.sam_max))
            liking = float(np.clip(5.0 + rng.normal(0.0, 1.8), dataset_cfg.sam_min, dataset_cfg.sam_max))
            # Match real DEAP data_preprocessed_python: .dat arrays are indexed by
            # Experiment_id - 1.
            labels[exp_idx] = (v, a, d, liking)

            # 32-ch EEG: alpha (10 Hz) + beta (20 Hz) + noise in ~[-50, +50] uV.
            alpha_amp = 10.0 if a < 5.0 else 5.0
            beta_amp = 6.0 if a >= 5.0 else 3.0
            phase_offsets = rng.uniform(0.0, 2.0 * np.pi, size=(32, 1))
            eeg_alpha = alpha_amp * np.sin(2.0 * np.pi * 10.0 * t + phase_offsets)
            eeg_beta = beta_amp * np.sin(2.0 * np.pi * 20.0 * t + phase_offsets * 0.5)
            eeg_noise = rng.normal(0.0, 8.0, size=(32, n_samples))
            eeg = eeg_alpha + eeg_beta + eeg_noise
            eeg *= rng.uniform(0.85, 1.15, size=(32, 1))
            subj_ch = (subj_num - 1) % 32
            subj_sign = 1.0 if (subj_num - 1) % 2 == 0 else -1.0
            valence_sign = 1.0 if v >= 5.0 else -1.0
            eeg[subj_ch, :] *= 1.0 + 0.35 * subj_sign * valence_sign
            eeg[:, :baseline_end] *= 0.7
            data[exp_idx, :32, :] = eeg

            # Unused peripheral channels populated with low-amplitude noise.
            data[exp_idx, 32:36, :] = rng.normal(0.0, 2.0, size=(4, n_samples))
            data[exp_idx, 37, :] = rng.normal(0.0, 0.5, size=n_samples)
            data[exp_idx, 39, :] = 36.5 + rng.normal(0.0, 0.05, size=n_samples)

            # EDA (GSR, channel 36): slow tonic drift + phasic SCR bumps in [1e4, 5e5] Ohm.
            tonic = 1.2e5 + 1.5e4 * np.sin(2.0 * np.pi * 0.015 * t)
            bump_center = 15.0 + float(rng.uniform(0.0, 30.0))
            phasic = 2.0e4 * float(rng.uniform(0.8, 1.25)) * np.exp(-0.5 * ((t - bump_center) / 3.5) ** 2)
            data[exp_idx, 36, :] = tonic + phasic + rng.normal(0.0, 500.0, size=n_samples)

            # PPG (BVP, channel 38): ~1.1 Hz (66 bpm) pulsatile waveform with dicrotic notch.
            hr_hz = 1.05 + 0.08 * (a / 9.0)
            ppg = (
                np.sin(2.0 * np.pi * hr_hz * t)
                + 0.35 * np.sin(4.0 * np.pi * hr_hz * t - 0.6)
                + rng.normal(0.0, 0.05, size=n_samples)
            )
            data[exp_idx, 38, :] = ppg

            csv_rows.append(
                [
                    subj_num,
                    trial_idx + 1,
                    exp_id,
                    f"{v:.6f}",
                    f"{a:.6f}",
                    f"{d:.6f}",
                    f"{liking:.6f}",
                ]
            )

        dat_path = raw_dir / f"{subject_id}.dat"
        with dat_path.open("wb") as handle:
            pickle.dump({"data": data, "labels": labels}, handle, protocol=2)
        created_dats.append(dat_path)

    ratings_path = raw_dir / "participant_ratings.csv"
    with ratings_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["Participant_id", "Trial", "Experiment_id", "Valence", "Arousal", "Dominance", "Liking"]
        )
        writer.writerows(csv_rows)

    return sorted(created_dats)
