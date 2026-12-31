"""Pure-NumPy + stdlib synthetic BIDS DENS (ds003751) fixture generator."""

import json
import shutil
from pathlib import Path
from typing import Final

import numpy as np

from samav.config.schema import DatasetConfig
from samav.errors import DataIngestionError

_N_EGI_CHANNELS: Final[int] = 129
_N_TOTAL_CHANNELS: Final[int] = 132
_CHANNEL_NAMES: Final[tuple[str, ...]] = (
    *(f"E{idx}" for idx in range(1, _N_EGI_CHANNELS + 1)),
    "ECG",
    "EMG",
    "EMG_2",
)
_BASE_QUADRANT_RATINGS: Final[tuple[tuple[float, float], ...]] = (
    (2.8, 2.6),  # 1: LALV
    (7.4, 7.2),  # 2: HAHV
    (2.6, 7.4),  # 3: HALV
    (2.6, 7.4),  # 4: HALV
    (7.2, 2.7),  # 5: LAHV
    (7.4, 7.2),  # 6: HAHV
    (7.2, 2.7),  # 7: LAHV
    (2.8, 2.6),  # 8: LALV
    (2.8, 2.6),  # 9: LALV
    (7.4, 7.2),  # 10: HAHV
    (2.6, 7.4),  # 11: HALV
    (7.2, 2.7),  # 12: LAHV
)
_SYNTHETIC_SET_FORMAT: Final[str] = "samav_synthetic_fdt_v2"
_REST_START_SAMPLES: Final[int] = 500
_REST_DURATION_SEC: Final[int] = 80
_TRIAL_STRIDE_SEC: Final[int] = 64
_TAIL_PADDING_SAMPLES: Final[int] = 500


def _assign_subject_stimuli(
    num_subjects: int,
    *,
    min_trials: int,
    max_trials: int,
    pool_size: int,
) -> list[list[int]]:
    """Assign core + round-robin extra stimuli so every emitted stimulus has >= 2 subjects."""
    core = list(range(1, min_trials + 1))
    extras = list(range(min_trials + 1, pool_size + 1))
    span = max(1, max_trials - min_trials + 1)

    assignments: list[list[int]] = []
    for subj_idx in range(num_subjects):
        if span >= 3:
            target_trials = min_trials + 1 + (subj_idx % 2)
        else:
            target_trials = min_trials + (subj_idx % span)
        target_trials = min(target_trials, max_trials)
        extra_needed = target_trials - len(core)
        chosen_extras: list[int] = []
        if extras and extra_needed > 0:
            # Pair subjects (0,2), (1,3), ... so each extra stimulus appears on >= 2 subjects.
            if (subj_idx % 2) == 0:
                chosen_extras = extras[: min(extra_needed, len(extras))]
            else:
                reversed_extras = list(reversed(extras))
                chosen_extras = sorted(reversed_extras[: min(extra_needed, len(reversed_extras))])
        assignments.append([*core, *chosen_extras])
    return assignments


def _generate_subject_ratings(
    stimulus_ids: list[int],
    *,
    subj_idx: int,
    rng: np.random.Generator,
    sam_min: float,
    sam_max: float,
) -> list[tuple[str, float, float, float, float]]:
    """Generate balanced 4-quadrant SAM ratings with minority-subject discordance."""
    rows: list[tuple[str, float, float, float, float]] = []
    is_discordant_subject = (subj_idx % 4) == 3
    for pos, stim_id in enumerate(stimulus_ids):
        base_v, base_a = _BASE_QUADRANT_RATINGS[(stim_id - 1) % len(_BASE_QUADRANT_RATINGS)]
        if is_discordant_subject:
            # Flip both axes across 5.0 (quadrant-preserving bijection) so 1/4 of subjects
            # disagree with consensus quadrant while keeping valence/arousal classes balanced.
            base_v = 10.0 - base_v
            base_a = 10.0 - base_a
        if (stim_id + subj_idx) % 2 == 0 and pos == 0:
            # Keep the neutral-band sample on the same side of 5.0 so fold classes stay balanced.
            val = float(np.clip(base_v + rng.uniform(-0.35, 0.35), sam_min, sam_max))
            aro = float(np.clip(5.15 if base_a >= 5.0 else 4.85, sam_min, sam_max))
        else:
            val = float(np.clip(base_v + rng.uniform(-0.5, 0.5), sam_min, sam_max))
            aro = float(np.clip(base_a + rng.uniform(-0.5, 0.5), sam_min, sam_max))
        dom = float(np.clip(rng.uniform(2.0, 8.0), sam_min, sam_max))
        lik = float(np.clip(rng.uniform(1.5, 4.8), 1.0, 5.0))
        stem = f"stim_{stim_id:02d}"
        rows.append((stem, round(val, 2), round(aro, 2), round(dom, 2), round(lik, 2)))
    return rows


def _synthesize_recording(
    *,
    raw_sr: int,
    total_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create contiguous float32 (132, total_samples) in uV with E129=0.0 online VREF."""
    n_eeg = _N_EGI_CHANNELS - 1
    data = np.empty((_N_TOTAL_CHANNELS, total_samples), dtype=np.float32)

    # E1..E128: large unfiltered DC offset + alpha/beta oscillation + noise.
    # Quantize frequencies to 0.1 Hz over a 10 s tile so repetition is phase-continuous.
    tile_n = min(total_samples, raw_sr * 10)
    freq_step = float(raw_sr) / float(tile_n)
    tt = np.arange(tile_n, dtype=np.float32) / np.float32(raw_sr)
    dc_offsets = rng.uniform(-6000.0, -2500.0, size=n_eeg).astype(np.float32)
    freqs_alpha = np.round(rng.uniform(8.5, 11.5, size=n_eeg) / freq_step) * freq_step
    freqs_beta = np.round(rng.uniform(16.0, 22.0, size=n_eeg) / freq_step) * freq_step
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_eeg).astype(np.float32)
    two_pi = np.float32(2.0 * np.pi)
    osc_tile = (
        dc_offsets[:, None]
        + np.float32(18.0)
        * np.sin((two_pi * freqs_alpha.astype(np.float32))[:, None] * tt[None, :] + phases[:, None])
        + np.float32(8.0)
        * np.sin(
            (two_pi * freqs_beta.astype(np.float32))[:, None] * tt[None, :]
            + (phases * np.float32(0.5))[:, None]
        )
    ).astype(np.float32, copy=False)

    eeg_view = data[:n_eeg]
    rng.standard_normal(size=(n_eeg, total_samples), dtype=np.float32, out=eeg_view)
    eeg_view *= np.float32(6.0)
    for start in range(0, total_samples, tile_n):
        end = min(start + tile_n, total_samples)
        eeg_view[:, start:end] += osc_tile[:, : end - start]

    # E129 (Cz / VREF) is identically 0.0 in raw DENS recordings; CAR reconstructs non-zero Cz.
    data[_N_EGI_CHANNELS - 1, :] = np.float32(0.0)

    # ECG: ~1.1 Hz QRS-like pulsatile waveform + mild baseline wander + noise.
    t = np.arange(total_samples, dtype=np.float32) / np.float32(raw_sr)
    hr_hz = np.float32(rng.uniform(1.0, 1.25))
    beat_phase = (t * hr_hz) % np.float32(1.0)
    qrs = np.float32(900.0) * np.exp(
        np.float32(-0.5) * ((beat_phase - np.float32(0.12)) / np.float32(0.012)) ** 2
    )
    t_wave = np.float32(180.0) * np.exp(
        np.float32(-0.5) * ((beat_phase - np.float32(0.36)) / np.float32(0.04)) ** 2
    )
    p_wave = np.float32(90.0) * np.exp(
        np.float32(-0.5) * ((beat_phase - np.float32(0.05)) / np.float32(0.02)) ** 2
    )
    ecg_view = data[_N_EGI_CHANNELS]
    rng.standard_normal(size=total_samples, dtype=np.float32, out=ecg_view)
    ecg_view *= np.float32(12.0)
    ecg_view += qrs + t_wave + p_wave + np.float32(20.0) * np.sin(two_pi * np.float32(0.25) * t)

    # Unused auxiliary EMG channels.
    emg_view = data[_N_EGI_CHANNELS + 1 :]
    rng.standard_normal(size=(2, total_samples), dtype=np.float32, out=emg_view)
    emg_view *= np.float32(5.0)
    return data


def _effective_synthetic_min_trials(dataset_cfg: DatasetConfig) -> int:
    """Keep synthetic fixtures richly populated (max-2..max) even when real min_trials is low."""
    min_trials = dataset_cfg.min_trials_per_subject or dataset_cfg.expected_trials_per_subject
    max_trials = dataset_cfg.max_trials_per_subject or dataset_cfg.expected_trials_per_subject
    if dataset_cfg.allow_variable_trials_per_subject and max_trials - min_trials > 2:
        return max(min_trials, max_trials - 2)
    return min_trials


def plan_synthetic_dens_trial_count(num_subjects: int, dataset_cfg: DatasetConfig) -> int:
    """Return the exact total trial count generated by generate_synthetic_dens_raw()."""
    min_trials = _effective_synthetic_min_trials(dataset_cfg)
    max_trials = dataset_cfg.max_trials_per_subject or dataset_cfg.expected_trials_per_subject
    pool_size = max(max_trials, dataset_cfg.synthetic_stimulus_pool_size or max_trials)
    assignments = _assign_subject_stimuli(
        num_subjects,
        min_trials=min_trials,
        max_trials=max_trials,
        pool_size=pool_size,
    )
    return sum(len(stim_ids) for stim_ids in assignments)


def generate_synthetic_dens_raw(
    raw_dir: Path,
    dataset_cfg: DatasetConfig,
    *,
    num_subjects: int,
    seed: int = 42,
) -> list[Path]:
    """Generate deterministic pure-NumPy synthetic BIDS DENS raw files (zero mne/scipy)."""
    if not (dataset_cfg.min_synthetic_subjects <= num_subjects <= dataset_cfg.max_synthetic_subjects):
        msg = (
            f"Synthetic DENS subject count {num_subjects} outside "
            f"[{dataset_cfg.min_synthetic_subjects}, {dataset_cfg.max_synthetic_subjects}]"
        )
        raise DataIngestionError(msg)

    raw_sr = dataset_cfg.raw_sample_rate_hz or 250
    min_trials = _effective_synthetic_min_trials(dataset_cfg)
    max_trials = dataset_cfg.max_trials_per_subject or dataset_cfg.expected_trials_per_subject
    pool_size = max(max_trials, dataset_cfg.synthetic_stimulus_pool_size or max_trials)

    raw_dir.mkdir(parents=True, exist_ok=True)
    for child in list(raw_dir.iterdir()):
        if child.name.startswith("sub-") and child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)

    (raw_dir / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "DENS Synthetic",
                "BIDSVersion": "1.6.0",
                "License": "CC0",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    assignments = _assign_subject_stimuli(
        num_subjects,
        min_trials=min_trials,
        max_trials=max_trials,
        pool_size=pool_size,
    )
    rng = np.random.default_rng(seed)

    participant_lines = ["participant_id\tage\tsex"]
    created_dirs: list[Path] = []
    rest_end_sample = _REST_START_SAMPLES + _REST_DURATION_SEC * raw_sr
    first_stm_sample = rest_end_sample + 500
    stride_samples = _TRIAL_STRIDE_SEC * raw_sr

    for subj_idx in range(num_subjects):
        bids_id = f"sub-syn{subj_idx + 1:03d}"
        participant_lines.append(f"{bids_id}\t{22 + (subj_idx % 8)}\t{'F' if subj_idx % 2 else 'M'}")
        subj_dir = raw_dir / bids_id
        eeg_dir = subj_dir / "eeg"
        beh_dir = subj_dir / "beh"
        eeg_dir.mkdir(parents=True, exist_ok=True)
        beh_dir.mkdir(parents=True, exist_ok=True)

        stim_ids = assignments[subj_idx]
        total_samples = first_stm_sample + len(stim_ids) * stride_samples + _TAIL_PADDING_SAMPLES
        recording = _synthesize_recording(
            raw_sr=raw_sr,
            total_samples=total_samples,
            rng=rng,
        )

        fdt_name = f"{bids_id}_task-Emotion_eeg.fdt"
        set_path = eeg_dir / f"{bids_id}_task-Emotion_eeg.set"
        fdt_path = eeg_dir / fdt_name
        json_path = eeg_dir / f"{bids_id}_task-emotion_eeg.json"
        events_path = eeg_dir / f"{bids_id}_task-emotion_events.tsv"
        beh_path = beh_dir / f"{bids_id}_task-Emotion_beh.tsv"

        recording.tofile(fdt_path)
        set_payload = {
            "format": _SYNTHETIC_SET_FORMAT,
            "datfile": fdt_name,
            "srate": raw_sr,
            "nbchan": _N_TOTAL_CHANNELS,
            "pnts": total_samples,
            "chanlocs": [{"labels": name} for name in _CHANNEL_NAMES],
        }
        set_path.write_text(json.dumps(set_payload, indent=2) + "\n", encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {
                    "SamplingFrequency": raw_sr,
                    "EEGChannelCount": _N_EGI_CHANNELS,
                    "ECGChannelCount": 1,
                    "EMGChannelCount": 2,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        event_lines = ["onset\tduration\ttrial_type\tlabel"]
        event_lines.append(f"{_REST_START_SAMPLES}\t0\tbase\tbase")
        event_lines.append(f"{rest_end_sample}\t0\tbend\tbend")
        beh_rows = _generate_subject_ratings(
            stim_ids,
            subj_idx=subj_idx,
            rng=rng,
            sam_min=dataset_cfg.sam_min,
            sam_max=dataset_cfg.sam_max,
        )
        beh_lines = ["stimuliName\tvalence\tarousal\tdominance\tliking"]
        for t_idx, (stem, val, aro, dom, lik) in enumerate(beh_rows):
            stm_onset = first_stm_sample + t_idx * stride_samples
            vlnc_onset = stm_onset + dataset_cfg.trial_sec * raw_sr + 125
            event_lines.append(f"{stm_onset}\t0\tstm\t{stem}_Click")
            event_lines.append(f"{vlnc_onset}\t0\tvlnc\tvlnc")
            beh_lines.append(f"{stem}.mp4\t{val}\t{aro}\t{dom}\t{lik}")

        events_path.write_text("\n".join(event_lines) + "\n", encoding="utf-8")
        beh_path.write_text("\n".join(beh_lines) + "\n", encoding="utf-8")
        created_dirs.append(subj_dir)

    (raw_dir / "participants.tsv").write_text(
        "\n".join(participant_lines) + "\n",
        encoding="utf-8",
    )
    return created_dirs
