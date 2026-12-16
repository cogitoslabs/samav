"""Negative leakage-injection and verification gate tests for P1-S04."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.data.verifier import MANIFEST_ARROW_SCHEMA
from samav.errors import LeakageError
from samav.splits.generator import generate_protocol_split
from samav.splits.schemas import SPLIT_ARROW_SCHEMA
from samav.splits.verifier import (
    assert_no_leakage,
    build_fold_heatmap_data,
    build_fold_inspection_view,
    compute_fold_class_balance,
    load_manifest_for_splits,
    verify_splits_dir,
)


def _make_manifest(
    *,
    num_subjects: int = 8,
    num_stimuli: int = 8,
    windows_per_trial: int = 2,
    force_single_class_subject: str | None = None,
) -> pa.Table:
    rows: dict[str, list[object]] = {field.name: [] for field in MANIFEST_ARROW_SCHEMA}
    wid = 0
    for subj_num in range(1, num_subjects + 1):
        subject_id = f"s{subj_num:02d}"
        for trial_idx in range(num_stimuli):
            stim_id = ((trial_idx + subj_num - 1) % num_stimuli) + 1
            if force_single_class_subject == subject_id:
                val_bin = 0
                aro_bin = 0
            else:
                val_bin = (subj_num + stim_id) % 2
                aro_bin = (subj_num + stim_id // 2) % 2
            quad = (
                "HAHV"
                if (val_bin == 1 and aro_bin == 1)
                else ("HALV" if val_bin == 1 else ("LAHV" if aro_bin == 1 else "LALV"))
            )
            for win_idx in range(windows_per_trial):
                rows["window_id"].append(wid)
                rows["dataset"].append("deap")
                rows["subject_id"].append(subject_id)
                rows["stimulus_id"].append(stim_id)
                rows["trial_idx"].append(trial_idx)
                rows["window_idx"].append(win_idx)
                rows["signal_path"].append(f"signals/{subject_id}.npz")
                rows["start_sample"].append(10 + win_idx * 10)
                rows["end_sample"].append(20 + win_idx * 10)
                rows["baseline_end_sample"].append(8)
                rows["sample_rate_hz"].append(8)
                rows["valence_raw"].append(7.0 if val_bin == 1 else 3.0)
                rows["arousal_raw"].append(7.0 if aro_bin == 1 else 3.0)
                rows["dominance_raw"].append(5.0)
                rows["liking_raw"].append(5.0)
                rows["valence_bin"].append(val_bin)
                rows["arousal_bin"].append(aro_bin)
                rows["quadrant"].append(quad)
                rows["is_neutral_valence"].append(False)
                rows["is_neutral_arousal"].append(False)
                rows["is_valid_signal"].append(True)
                rows["audit_consensus_valence"].append(5.0)
                rows["audit_consensus_arousal"].append(5.0)
                rows["audit_consensus_quadrant"].append("HAHV")
                rows["audit_is_concordant"].append(True)
                rows["audit_consensus_agreement_ratio"].append(1.0)
                wid += 1
    arrays = [pa.array(rows[f.name], type=f.type) for f in MANIFEST_ARROW_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=MANIFEST_ARROW_SCHEMA)


def _rewrite_split_rows(
    split_table: pa.Table,
    rows: list[dict[str, object]],
) -> pa.Table:
    cols = {
        field.name: pa.array([row[field.name] for row in rows], type=field.type)
        for field in SPLIT_ARROW_SCHEMA
    }
    return pa.Table.from_arrays(list(cols.values()), schema=SPLIT_ARROW_SCHEMA)


def test_leakage_gate_catches_shared_window_id() -> None:
    """(a) Duplicate/shared window_id across train/test triggers LeakageError."""
    manifest = _make_manifest(num_subjects=8, num_stimuli=40)
    loso = generate_protocol_split(manifest, protocol="loso", num_folds=4, seed=42)
    rows = loso.to_pylist()
    train_row = next(r for r in rows if r["fold_id"] == 0 and r["role"] == "train")
    rows.append(
        {
            "protocol": "loso",
            "fold_id": 0,
            "window_id": train_row["window_id"],
            "role": "test",
        }
    )
    corrupt = _rewrite_split_rows(loso, rows)
    with pytest.raises(LeakageError, match="duplicate window_id"):
        assert_no_leakage(manifest, corrupt, "loso")


def test_leakage_gate_catches_split_trial_integrity() -> None:
    """(b) Splitting windows from the same (subject_id, trial_idx) triggers LeakageError."""
    manifest = _make_manifest(windows_per_trial=2)
    loso = generate_protocol_split(manifest, protocol="loso", num_folds=4, seed=42)
    rows = loso.to_pylist()

    # Move only ONE window of a 2-window trial from train to test in fold 0.
    train_rows_f0 = [r for r in rows if r["fold_id"] == 0 and r["role"] == "train"]
    target_wid = train_rows_f0[0]["window_id"]
    for row in rows:
        if row["fold_id"] == 0 and row["window_id"] == target_wid:
            row["role"] = "test"
            break

    corrupt = _rewrite_split_rows(loso, rows)
    with pytest.raises(LeakageError, match="trial integrity violated"):
        assert_no_leakage(manifest, corrupt, "loso")


def test_leakage_gate_catches_subject_leak_in_loso_and_bi_disjoint() -> None:
    """(c) Leaked subject_id across roles triggers LeakageError in LOSO and Bi-Disjoint."""
    manifest = _make_manifest(num_subjects=8, num_stimuli=40)
    m_rows = manifest.to_pylist()
    wid_to_info = {r["window_id"]: r for r in m_rows}

    # LOSO subject leak: move an entire trial (both windows) of a train subject into test.
    loso = generate_protocol_split(manifest, protocol="loso", num_folds=4, seed=42)
    loso_rows = loso.to_pylist()
    first_train = next(r for r in loso_rows if r["fold_id"] == 0 and r["role"] == "train")
    t_info = wid_to_info[first_train["window_id"]]
    for row in loso_rows:
        if row["fold_id"] == 0:
            info = wid_to_info[row["window_id"]]
            if (info["subject_id"], info["trial_idx"]) == (
                t_info["subject_id"],
                t_info["trial_idx"],
            ):
                row["role"] = "test"
    with pytest.raises(LeakageError, match="leaked subject_id"):
        assert_no_leakage(manifest, _rewrite_split_rows(loso, loso_rows), "loso")

    # Bi-Disjoint subject leak: assign a test-subject / non-test-stimulus trial into train.
    bi = generate_protocol_split(manifest, protocol="bi_disjoint", num_folds=4, seed=42)
    bi_rows = bi.to_pylist()
    test_subjects_f0 = {
        wid_to_info[r["window_id"]]["subject_id"]
        for r in bi_rows
        if r["fold_id"] == 0 and r["role"] == "test"
    }
    test_stims_f0 = {
        wid_to_info[r["window_id"]]["stimulus_id"]
        for r in bi_rows
        if r["fold_id"] == 0 and r["role"] == "test"
    }
    val_stims_f0 = {
        wid_to_info[r["window_id"]]["stimulus_id"]
        for r in bi_rows
        if r["fold_id"] == 0 and r["role"] == "val"
    }
    leaked_pair: tuple[str, int] | None = None
    for r in bi_rows:
        if r["fold_id"] == 0 and r["role"] == "excluded":
            info = wid_to_info[r["window_id"]]
            if (
                info["subject_id"] in test_subjects_f0
                and info["stimulus_id"] not in test_stims_f0
                and info["stimulus_id"] not in val_stims_f0
            ):
                leaked_pair = (str(info["subject_id"]), int(info["trial_idx"]))
                break
    assert leaked_pair is not None
    for row in bi_rows:
        if row["fold_id"] == 0:
            info = wid_to_info[row["window_id"]]
            if (info["subject_id"], info["trial_idx"]) == leaked_pair:
                row["role"] = "train"
    with pytest.raises(LeakageError, match="leaked subject_id"):
        assert_no_leakage(manifest, _rewrite_split_rows(bi, bi_rows), "bi_disjoint")


def test_leakage_gate_catches_stimulus_leak_in_lso_and_bi_disjoint() -> None:
    """(d) Leaked stimulus_id across roles triggers LeakageError in LSO and Bi-Disjoint."""
    manifest = _make_manifest(num_subjects=8, num_stimuli=40)
    wid_to_info = {r["window_id"]: r for r in manifest.to_pylist()}

    # LSO stimulus leak: move one entire train trial into test.
    lso = generate_protocol_split(manifest, protocol="lso", num_folds=4, seed=42)
    lso_rows = lso.to_pylist()
    first_train = next(r for r in lso_rows if r["fold_id"] == 0 and r["role"] == "train")
    t_info = wid_to_info[first_train["window_id"]]
    for row in lso_rows:
        if row["fold_id"] == 0:
            info = wid_to_info[row["window_id"]]
            if (info["subject_id"], info["trial_idx"]) == (
                t_info["subject_id"],
                t_info["trial_idx"],
            ):
                row["role"] = "test"
    with pytest.raises(LeakageError, match="leaked stimulus_id"):
        assert_no_leakage(manifest, _rewrite_split_rows(lso, lso_rows), "lso")

    # Bi-Disjoint stimulus leak: move an excluded (non-test-subject, test-stimulus) trial to train.
    bi = generate_protocol_split(manifest, protocol="bi_disjoint", num_folds=4, seed=42)
    bi_rows = bi.to_pylist()
    test_subjects_f0 = {
        wid_to_info[r["window_id"]]["subject_id"]
        for r in bi_rows
        if r["fold_id"] == 0 and r["role"] == "test"
    }
    val_subjects_f0 = {
        wid_to_info[r["window_id"]]["subject_id"]
        for r in bi_rows
        if r["fold_id"] == 0 and r["role"] == "val"
    }
    test_stims_f0 = {
        wid_to_info[r["window_id"]]["stimulus_id"]
        for r in bi_rows
        if r["fold_id"] == 0 and r["role"] == "test"
    }
    leaked_pair: tuple[str, int] | None = None
    for r in bi_rows:
        if r["fold_id"] == 0 and r["role"] == "excluded":
            info = wid_to_info[r["window_id"]]
            if (
                info["stimulus_id"] in test_stims_f0
                and info["subject_id"] not in test_subjects_f0
                and info["subject_id"] not in val_subjects_f0
            ):
                leaked_pair = (str(info["subject_id"]), int(info["trial_idx"]))
                break
    assert leaked_pair is not None
    for row in bi_rows:
        if row["fold_id"] == 0:
            info = wid_to_info[row["window_id"]]
            if (info["subject_id"], info["trial_idx"]) == leaked_pair:
                row["role"] = "train"
    with pytest.raises(LeakageError, match="leaked stimulus_id"):
        assert_no_leakage(manifest, _rewrite_split_rows(bi, bi_rows), "bi_disjoint")


def test_leakage_gate_catches_missing_unknown_empty_single_class_and_forbidden_excluded() -> None:
    """(e, f, g) Missing/unknown windows, empty roles, single-class collapse, forbidden excluded."""
    manifest = _make_manifest(num_subjects=8, num_stimuli=40)
    loso = generate_protocol_split(manifest, protocol="loso", num_folds=4, seed=42)
    rows = loso.to_pylist()

    # Missing window in fold 0.
    with pytest.raises(LeakageError, match="missing 1 manifest windows"):
        assert_no_leakage(manifest, _rewrite_split_rows(loso, rows[1:]), "loso")

    # Unknown window_id foreign key.
    bad_fk = list(rows)
    bad_fk[0] = {**bad_fk[0], "window_id": 999_999}
    with pytest.raises(LeakageError, match="unknown manifest window_id"):
        assert_no_leakage(manifest, _rewrite_split_rows(loso, bad_fk), "loso")

    # Empty role (all val moved to train in fold 0 -> also triggers missing/empty check).
    no_val = [
        {**r, "role": "train"} if (r["fold_id"] == 0 and r["role"] == "val") else r for r in rows
    ]
    with pytest.raises(LeakageError, match="role=val is empty"):
        assert_no_leakage(manifest, _rewrite_split_rows(loso, no_val), "loso")

    # Forbidden 'excluded' role in LOSO.
    with_excl = list(rows)
    with_excl[0] = {**with_excl[0], "role": "excluded"}
    with pytest.raises(LeakageError, match="excluded"):
        assert_no_leakage(manifest, _rewrite_split_rows(loso, with_excl), "loso")

    # Single-class binary collapse: force s01 to only class 0 and run k=8 LOSO (1 subject/fold).
    collapsed = _make_manifest(num_subjects=8, num_stimuli=8, force_single_class_subject="s01")
    loso_8 = generate_protocol_split(collapsed, protocol="loso", num_folds=8, seed=42)
    with pytest.raises(LeakageError, match=r"protocol=loso fold_id=.*role=.*missing valence_bin"):
        assert_no_leakage(collapsed, loso_8, "loso", require_both_classes=True)

    # Disabling require_both_classes allows the non-standard single-class ablation.
    summary = assert_no_leakage(collapsed, loso_8, "loso", require_both_classes=False)
    assert summary.passed is True


def test_verify_splits_dir_catches_tampering_stale_parquet_and_manifest_drift(
    tmp_path: Path,
) -> None:
    """(h) verify_splits_dir catches hash tampering, unexpected *.parquet, and manifest drift."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert cfg.splits is not None
    proc_dir = tmp_path / "processed" / "deap"
    splits_dir = tmp_path / "splits" / "deap"
    proc_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)

    manifest = _make_manifest(num_subjects=8, num_stimuli=40)
    pq.write_table(manifest, proc_dir / "manifest.parquet", compression="zstd")

    for proto in cfg.splits.protocols:
        tbl = generate_protocol_split(manifest, protocol=proto, num_folds=4, seed=42)
        pq.write_table(tbl, splits_dir / f"{proto}.parquet", compression="zstd")

    # First verify without split_audit.json -> passes.
    initial_report = verify_splits_dir(
        proc_dir,
        splits_dir,
        cfg.splits,
        dataset="deap",
        is_synthetic=True,
        check_dvc=False,
    )
    assert initial_report.passed is True

    # Write split_audit.json with a tampered hash for loso.
    tampered = initial_report.model_dump(mode="json")
    tampered["protocols"]["loso"]["split_sha256"] = "f" * 64
    (splits_dir / "split_audit.json").write_text(json.dumps(tampered), encoding="utf-8")

    tamper_report = verify_splits_dir(
        proc_dir,
        splits_dir,
        cfg.splits,
        dataset="deap",
        is_synthetic=True,
        check_dvc=False,
    )
    assert tamper_report.passed is False
    assert any("tampering" in err.lower() for err in tamper_report.errors)

    # Write valid split_audit.json, then add unexpected stale *.parquet.
    (splits_dir / "split_audit.json").write_text(
        json.dumps(initial_report.model_dump(mode="json")),
        encoding="utf-8",
    )
    (splits_dir / "old_extra.parquet").write_bytes(b"stale")
    stale_report = verify_splits_dir(
        proc_dir,
        splits_dir,
        cfg.splits,
        dataset="deap",
        is_synthetic=True,
        check_dvc=False,
    )
    assert stale_report.passed is False
    assert any("Unexpected stale Parquet" in err for err in stale_report.errors)

    # Remove stale file and modify manifest.parquet to trigger manifest drift warning.
    (splits_dir / "old_extra.parquet").unlink()
    drifted_manifest = _make_manifest(num_subjects=8, num_stimuli=40, windows_per_trial=2)
    drifted_rows = drifted_manifest.to_pylist()
    drifted_rows[0]["valence_raw"] = 8.5
    drifted_cols = {
        field.name: pa.array([row[field.name] for row in drifted_rows], type=field.type)
        for field in MANIFEST_ARROW_SCHEMA
    }
    pq.write_table(
        pa.Table.from_arrays(list(drifted_cols.values()), schema=MANIFEST_ARROW_SCHEMA),
        proc_dir / "manifest.parquet",
        compression="zstd",
    )
    drift_report = verify_splits_dir(
        proc_dir,
        splits_dir,
        cfg.splits,
        dataset="deap",
        is_synthetic=True,
        check_dvc=False,
    )
    assert drift_report.passed is True
    assert any("manifest.parquet SHA-256 differs" in w for w in drift_report.warnings)

    # Size bound enforcement on split Parquet and audit column rejection.
    tiny_cfg = cfg.splits.model_copy(update={"max_split_parquet_bytes": 1024})
    oversized_report = verify_splits_dir(
        proc_dir,
        splits_dir,
        tiny_cfg,
        dataset="deap",
        is_synthetic=True,
        check_dvc=False,
    )
    assert oversized_report.passed is False
    assert any("exceeds cap" in err for err in oversized_report.errors)

    with pytest.raises(LeakageError, match="forbidden from reading audit column"):
        load_manifest_for_splits(
            proc_dir,
            columns=("window_id", "audit_is_concordant"),
            max_manifest_bytes=cfg.splits.max_manifest_bytes,
        )


def test_pandas_interop_and_ui_heatmap_and_balance_helpers() -> None:
    """(i, j) pandas DataFrame interop and UI heatmap/balance helpers (absent & conflict)."""
    manifest = _make_manifest(num_subjects=4, num_stimuli=4, windows_per_trial=1)
    bi = generate_protocol_split(manifest, protocol="bi_disjoint", num_folds=4, seed=42)

    # pandas.DataFrame interop on assert_no_leakage
    manifest_pd: object = manifest.to_pandas()
    bi_pd: object = bi.to_pandas()
    mod = type(manifest_pd).__module__
    assert mod == "pandas" or mod.startswith("pandas.")
    summary = assert_no_leakage(manifest_pd, bi_pd, "bi_disjoint", require_both_classes=False)
    assert summary.passed is True

    # Absent cell check: drop (s04, stim_id 4) from manifest to create an absent cell (-1).
    m_rows = manifest.to_pylist()
    dropped = [r for r in m_rows if not (r["subject_id"] == "s04" and r["stimulus_id"] == 4)]
    cols = {
        field.name: pa.array([row[field.name] for row in dropped], type=field.type)
        for field in MANIFEST_ARROW_SCHEMA
    }
    manifest_with_absent = pa.Table.from_arrays(list(cols.values()), schema=MANIFEST_ARROW_SCHEMA)
    bi_absent = generate_protocol_split(
        manifest_with_absent,
        protocol="bi_disjoint",
        num_folds=4,
        seed=42,
    )
    heatmap = build_fold_heatmap_data(manifest_with_absent, bi_absent, fold_id=0)
    assert heatmap.role_codes[3][3] == -1
    assert heatmap.window_counts[3][3] == 0

    balance = compute_fold_class_balance(manifest_with_absent, bi_absent, fold_id=0)
    assert set(balance.keys()) == {"train", "val", "test"}
    assert balance["test"].window_count > 0
    combined_heatmap, combined_balance = build_fold_inspection_view(
        manifest_with_absent, bi_absent, fold_id=0
    )
    assert combined_heatmap == heatmap
    assert combined_balance == balance

    # Conflicting roles inside one (subject_id, stimulus_id) cell raises LeakageError.
    manifest_2win = _make_manifest(num_subjects=4, num_stimuli=4, windows_per_trial=2)
    bi_2win = generate_protocol_split(manifest_2win, protocol="bi_disjoint", num_folds=4, seed=42)
    b_rows = bi_2win.to_pylist()
    first_test_f0 = next(r for r in b_rows if r["fold_id"] == 0 and r["role"] == "test")
    for row in b_rows:
        if row["fold_id"] == 0 and row["window_id"] == first_test_f0["window_id"]:
            row["role"] = "train"
            break
    with pytest.raises(LeakageError, match="Conflicting roles"):
        build_fold_heatmap_data(manifest_2win, _rewrite_split_rows(bi_2win, b_rows), fold_id=0)


def test_verify_splits_dir_preserves_nonzero_leak_counts_on_failed_protocol(
    tmp_path: Path,
) -> None:
    """Verify B-6: verify_splits_dir reports exact non-zero leak counts instead of zeros."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert cfg.splits is not None
    proc_dir = tmp_path / "processed" / "deap"
    splits_dir = tmp_path / "splits" / "deap"
    proc_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)

    manifest = _make_manifest(num_subjects=8, num_stimuli=40)
    pq.write_table(manifest, proc_dir / "manifest.parquet", compression="zstd")

    wid_to_info = {r["window_id"]: r for r in manifest.to_pylist()}
    for proto in cfg.splits.protocols:
        tbl = generate_protocol_split(manifest, protocol=proto, num_folds=4, seed=42)
        if proto == "loso":
            # Inject a full-trial subject leak from train into test in fold 0.
            rows = tbl.to_pylist()
            first_train = next(r for r in rows if r["fold_id"] == 0 and r["role"] == "train")
            t_info = wid_to_info[first_train["window_id"]]
            for row in rows:
                if row["fold_id"] == 0:
                    info = wid_to_info[row["window_id"]]
                    if (info["subject_id"], info["trial_idx"]) == (
                        t_info["subject_id"],
                        t_info["trial_idx"],
                    ):
                        row["role"] = "test"
            tbl = _rewrite_split_rows(tbl, rows)
        pq.write_table(tbl, splits_dir / f"{proto}.parquet", compression="zstd")

    report = verify_splits_dir(
        proc_dir,
        splits_dir,
        cfg.splits,
        dataset="deap",
        is_synthetic=True,
        check_dvc=False,
    )
    assert report.passed is False
    loso_summary = report.protocols["loso"]
    assert loso_summary.passed is False
    assert loso_summary.subject_leaks > 0
    assert loso_summary.num_folds == 4
    assert loso_summary.split_sha256 != "0" * 64
