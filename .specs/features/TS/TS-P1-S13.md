---
title: "SAMAV Design Spec P1-S13: Frozen EDA Foundation Model Integration"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S13"
version: "1.0"
status: "Design Updated"
date: 2026-12-29
tags:
  - SAMAV
  - phase-1
  - R1-3
  - design-spec
  - P1-S13
  - EDA
  - EDAMAME
  - UME
  - full-multimodal-teacher
  - MLOps
  - streamlit
---

# Design Specification — P1-S13: Frozen EDA Foundation Model Integration

## 1. Overview & Design Goals

**P1-S13** generalizes SAMAV's shared embedding engine (`P1-S08`/`P1-S09`) to `modality="eda"`, integrates the audited frozen **UME** (`PCC-Lab-USI/UME-eda-foundation-model`, alias `encoder="edamame"`, MIT license, $D=64$ @ $4\text{ Hz}$) and pure-NumPy **Mock** ($D=64$) EDA encoders, wires `eda` into **P1-S10**'s calm/neutral fold-local normalization, activates the 3-modality `full_multimodal` Teacher (`("eeg", "ppg", "eda")`, `model_name="full_multimodal_teacher"`) in **P1-S11**, and reuses **P1-S12**'s paired subject-level cluster bootstrap engine with **zero edits** to `src/samav/eval/` (or `src/samav/normalization/`) to quantify marginal EDA lift over the R1.2 `multimodal` (`eeg` + `ppg`) Teacher, `eeg_only` Teacher, and `R1.1` classical baseline.

### Core Design Principles
- **Zero Pipeline Duplication:** `src/samav/embeddings/eda_pipeline.py` is a thin torch-free facade delegating to `_run_embedding_pipeline()` in `eeg_pipeline.py`, mirroring `ppg_pipeline.py`.
- **100% Backward Compatibility:** Existing `P1-S08` EEG and `P1-S09` PPG `encoder_config_hash` SHA-256 digests remain bit-identical (new EDA/UME keys are appended to the hash payload strictly when `cfg.modality == "eda"`). `samav norm run/verify --modality all` and `samav teacher train/verify --mode all` preserve R1.2 `("eeg", "ppg")` / `("multimodal", "eeg_only")` scope unless `--eda-encoder` is explicitly passed.
- **Zero-Edit Upstream/Downstream Reuse:** `src/samav/normalization/` and `src/samav/eval/` require **zero code edits** (`NormalizationConfig.eda`, `configs/eval/full_multimodal.yaml`, and `TEACHER_MODE_TO_MODEL_NAME["full_multimodal"]` already exist in the live repo).
- **Strict Typing & Layer Isolation:** Passes `uv run mypy` (`strict = true`, `pydantic.mypy`) with zero `# type: ignore` comments and enforces AST + subprocess isolation for `[gpu]` dependencies (`torch`, `scipy`, `safetensors`, `huggingface_hub`) and UI modules.

### Decision Table

| # | Decision / Deviation | Choice | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| D-1 | Upstream EDA encoder & alias | `encoder_name = "edamame"` $\rightarrow$ `PCC-Lab-USI/UME-eda-foundation-model` @ SHA `6ee5a174525487ef8824b35d250f93bd923c74b2` | MIT-licensed, ungated (`requires_hf_token: false`), 1D `EfficientNetContrastive` pretrained on the 25,000h EDAMAME archive; ships pure `model.safetensors` (`366` tensors). |
| D-2 | DEAP Geneva `s01–s22` polarity | On-the-fly `-x` negation when `modality == "eda"`, `eda_deap_invert_geneva_resistance == True`, `dataset == "deap"`, `not is_synthetic`, and `1 <= int(sid[1:]) <= eda_deap_geneva_max_subject_idx` (`22`) | Harmonizes Geneva Ohm resistance drops with Twente nS conductance peaks & UME $\mu\text{S}$ pretraining without mutating `P1-S03` `.npz` files or `manifest_sha256`. |
| D-3 | 3-channel `(mixed, phasic, tonic)` split & pooling | Amplitude-preserving order-2 Butterworth low-pass SOS (`0.05 Hz`) on segment-local z-scored `z` (`T < ceil(sr / cutoff)` short-baseline `tonic = mean(z)` fallback) + unpadded `AdaptiveAvgPool1d(1)` | Preserves phasic-to-tonic amplitude ratios, avoids sub-cycle IIR ringing on $3\text{ s}$ (`12`-sample) baselines, and avoids $50\%\text{--}95\%$ padding dilution. |
| D-4 | Flatline guard & read-only verify parity | Count raw flatlines pre-preprocessing; persist in `ShardCheckpointMeta` & `EmbeddingAuditReport`; forward in `verify_embeddings()`; clamp `std` with `zscore_eps = 1e-6` so finite non-zero bias embeddings pass Gate 4 (`min_l2 > 1e-6`) | Preserves exact dataset-wide flatline totals across shard-cached resume and remote tarballs (which exclude `shards/`), and prevents detached-electrode flatlines from producing `NaN` or violating Gate 4. |
| D-5 | Multi-uncentered-modality Colab RO fallback | Require `all(...)` over uncentered modalities in `_has_embeddings_sentinel()` plus per-modality RO fallback in `_load_single_modality_input()` | Both `ppg` and `eda` set `centered_artifacts_emitted = False`; prevents false cache hits when only one uncentered modality exists locally while the other sits in `$SAMAV_COLAB_CACHE_RO`. |
| D-6 | `P1-S13` lift evaluation gating | Zero-edit `src/samav/eval/` (`eval=full_multimodal`); DoD gates on 4-gate **artifact/integrity verification** `report.passed == True` (`len(errors) == 0`), **not** scientific lift `report.gate1_overall_passed` (`--fail-on-gate` default `False`) | Quantifies marginal EDA lift and enforces schema/SHA/recomputation integrity without failing CI on physiologically neutral valence lift or random mock embeddings; final `@champion` selection is deferred to `P1-S17` (combining DEAP, `P1-S15` MAHNOB-HCI, and `P1-S16` identity probe). |
| D-7 | `dvc.yaml` canonical EEG encoder | Keep `--eeg-encoder luna` in `dvc.yaml`; support `--eeg-encoder reve` on CLI, Colab export, and Page 11 | Maintains 100% DAG alignment with existing `normalize_deap` and `train_teacher_deap_{multimodal,eeg_only}` stages while supporting controlled ablations against `reve`. |

---

## 2. External Contracts, Provenance & Build-Time Spikes

All external contracts were empirically verified against live artifacts on `2026-12-29`:

1. **HuggingFace Checkpoint (`PCC-Lab-USI/UME-eda-foundation-model`, commit `6ee5a174525487ef8824b35d250f93bd923c74b2`):**
   - *Provenance:* Verified via HuggingFace API (`/api/models/.../tree/<sha>`) and HTTP byte-range read (`bytes=0-65535`) of `model.safetensors` header + `config.json`.
   - *License & Access:* MIT license, public/ungated (`requires_hf_token: false`).
   - *Verified `config.json`:*
     ```json
     {
       "model_name": "efficientnet",
       "in_channels": 3,
       "stem_channels": 64,
       "kernel_size": 3,
       "head_channels": 248,
       "embedding_dim": 64,
       "num_mbconv_blocks": 16,
       "mbconv_channels": 64,
       "seq_len": 240,
       "dropout": 0.1,
       "stride": 2
     }
     ```
   - *Verified `model.safetensors` Tensor Inventory (`366` tensors total, all `F32` except `num_batches_tracked` `I64`):*
     - **Stem (`6` tensors):** `stem_conv.weight [64, 3, 3]` (`bias=False`), `stem_bn.{weight,bias,running_mean,running_var}` `[64]`, `stem_bn.num_batches_tracked []`.
     - **16 Identical `MBConv1D` Blocks (`mbconv_blocks.0`..`mbconv_blocks.15`, `16 × 22 = 352` tensors):**
       - `expand_conv.weight [256, 64, 1]` (`bias=False`, `expand_ratio=4`) + `expand_bn.{weight,bias,running_mean,running_var,num_batches_tracked}` (`6`).
       - `depthwise_conv.weight [256, 1, 3]` (`bias=False`, `groups=256`, `kernel_size=3`) + `depthwise_bn.{weight,bias,running_mean,running_var,num_batches_tracked}` (`6`).
       - `se_conv1.weight [16, 256, 1]`, `se_conv1.bias [16]`, `se_conv2.weight [256, 16, 1]`, `se_conv2.bias [256]` (`se_channels = int(64 * 0.25) = 16`, `4`).
       - `project_conv.weight [64, 256, 1]` (`bias=False`) + `project_bn.{weight,bias,running_mean,running_var,num_batches_tracked}` (`6`).
     - **Head (`6` tensors):** `head_conv.weight [248, 64, 1]` (`bias=False`) + `head_bn.{weight,bias,running_mean,running_var,num_batches_tracked}`.
     - **Embedding Projection (`2` tensors):** `embedding.weight [64, 248]`, `embedding.bias [64]`.
   - *Mandatory Build-Time Parity Gate (Activation, Stride, Residual, Preprocessing & Weights SHA-256):* Before completing build, run a mandatory numerical parity check of `_edamame_backbone.py` (and `decompose_eda_tonic_phasic()` channel order/cutoff) against upstream `UME` using the pinned `model.safetensors` (`6ee5a174525487ef8824b35d250f93bd923c74b2`) on a fixed seeded `(2, 3, 240)` `float32` input (`np.random.default_rng(0x554D45)`):
     1. Confirm exact activation (`SiLU`/`Swish`), `stem_conv` stride (`stride=2, padding=1`), `MBConv1D` stride schedule (`stride=1` in all 16 blocks vs. block-0 `stride=2`), residual skip rule (`x + out` when `stride == 1 and in_ch == out_ch`), and SE placement, achieving `max_abs_diff <= 1e-5` vs. upstream `UME`.
     2. Record the exact SHA-256 content hash of `model.safetensors` into `configs/embeddings/eda_edamame.yaml` (`weights_sha256`) for defense-in-depth provenance verification alongside the 40-char HF revision SHA.
     3. Commit a small golden fixture (`tests/fixtures/edamame_golden_output.json`) storing the seeded `(2, 3, 240)` input SHA-256 and expected `(2, 64)` output (plus a deterministic synthetic-weight golden output for offline CI). A `torch`-gated test verifies the golden fixture (against real weights when cached/available, and against the synthetic-weight golden fixture in headless offline CI without HF access).

2. **Canonical DEAP `.npz` Contract (`configs/dataset/deap.yaml`):**
   - Verified in live `configs/dataset/deap.yaml`: `sample_rate_hz: 128`, `expected_subjects: 32`, `expected_trials_per_subject: 40`, channel `{ raw_index: 36, name: EDA, modality: eda }` at canonical index `32` (`32` EEG channels `0..31`, `"EDA"` at `32`, `"PPG"` at `33`).
   - Synthetic DEAP (`deap_synthetic.py`) generates upward SCR peaks (`+2.0e4`); real DEAP `s01`–`s22` store resistance (inverted downward drops) and `s23`–`s32` store conductance.

3. **Parameter Budget & Teacher Size (Verified Empirically):**
   - Current flattened `SamavConfig`: `270` params; `+ 13` new `EmbeddingsConfig` fields `+ 8` `Teacher` `RunBundle.params` = **`291 <= MAX_RUN_PARAMS (384)`** (`93` slots of headroom).
   - `TeacherFusionNet` (`("eeg", "ppg", "eda")`, dims `{512, 768, 64}`, `proj_dim=128`, `latent_dim=128`): **`239,746`** params (`<= max_param_count = 1,000,000`). Mock (`{64, 64, 64}`, `32`, `32`): **`10,786`** params.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Modified Files

| Area | Action | Path | Responsibility |
| :--- | :--- | :--- | :--- |
| **Configs** | New | `configs/embeddings/_eda_base.yaml` | Shared EDA defaults, tonic cutoff (`0.05 Hz`), Geneva inversion (`True`, max `22`), `max_flatline_ratio` (`0.50`), security bounds. |
| **Configs** | New | `configs/embeddings/eda_edamame.yaml` | Pinned `PCC-Lab-USI/UME-eda-foundation-model` SHA, `model.safetensors`, $D=64$, $4\text{ Hz}$, UME architecture params. |
| **Configs** | New | `configs/embeddings/eda_mock.yaml` | Pure-NumPy mock EDA encoder ($D=64$, `128 Hz`, `batch_size: 64`). |
| **Configs** | New | `configs/teacher/full_multimodal.yaml` | `mode: full_multimodal`, `modalities: [eeg, ppg, eda]`, matching `configs/teacher/default.yaml` optimization/bounds. |
| **Schema** | Edit | `src/samav/config/schema.py` | Expand `EmbeddingModality`, `EncoderName`, `MODALITY_ALLOWED_ENCODERS`, `TeacherMode`, `TeacherModelName`; add 13 bounded EDA/UME fields (incl. `weights_sha256`) + cross-field validators. |
| **Embeddings** | Edit | `src/samav/embeddings/base.py` | Add `EDAEncoder` protocol, `create_eda_encoder()`, `SignalEncoder` union, `flatline_*` + `flatline_counted` fields on `ShardCheckpointMeta` & `EmbeddingAuditReport`, `modality == "eda"` hash extension. |
| **Embeddings** | Edit | `src/samav/embeddings/_adapter_utils.py` | Add `decompose_eda_tonic_phasic()` (3-channel `(B, 3, T)` SOS low-pass + short-segment fallback), `expected_edamame_encoder_keys(cfg)`, and `expected_edamame_encoder_specs(cfg)` (exact key/shape/dtype inventory). |
| **Embeddings** | New | `src/samav/embeddings/_edamame_backbone.py` | Audited MIT pure-PyTorch `EfficientNetContrastive` + `MBConv1D` using `TYPE_CHECKING` `_ModuleBase` stubs (zero `transformers`/`ume-eda`). |
| **Embeddings** | New | `src/samav/embeddings/eda_edamame.py` | Frozen `EdamameEncoder` adapter (lazy `torch`/`scipy`/`safetensors`/`huggingface_hub`, `(B, 3, T)` `encode_batch()` validator, AMP). |
| **Embeddings** | New | `src/samav/embeddings/eda_mock.py` | Pure-NumPy `MockEDAEncoder` ($D=64$, seed `0x5A4D4544`, deterministic non-zero bias for flatline Gate 4 safety). |
| **Embeddings** | New | `src/samav/embeddings/eda_pipeline.py` | Thin torch-free facade (`EdaEmbeddingRequest`, `run_eda_embedding_pipeline`) delegating to `_run_embedding_pipeline()`. |
| **Embeddings** | Edit | `src/samav/embeddings/_shards.py` | `load_valid_subject_shards()` returns `(win_tbl, base_tbl, meta)` so cached shards preserve `flatline_*` counts. |
| **Embeddings** | Edit | `src/samav/embeddings/eeg_pipeline.py` | Pass `is_synthetic` to `_extract_subject_shards()`; apply config-driven DEAP Geneva polarity negation; count raw flatlines; aggregate shard flatlines; log 4 flatline metrics in MLflow & `RunBundle`. |
| **Embeddings** | Edit | `src/samav/embeddings/job_spec.py` | Add `("eda", "edamame")` to `DVC_REGISTERED_MODALITY_ENCODERS`. |
| **Embeddings** | Edit | `src/samav/embeddings/verifier.py` | Accept & validate `flatline_window_count` / `flatline_baseline_count` / ratios / `max_flatline_ratio`; forward persisted counts in `verify_embeddings()`; deduplicate merged warnings. |
| **Teacher** | Edit | `src/samav/teacher/schemas.py` | Define `R1_2_TEACHER_MODES = ("multimodal", "eeg_only")`, `ALL_TEACHER_MODES = ("multimodal", "eeg_only", "full_multimodal")`, keep `TEACHER_MODES = R1_2_TEACHER_MODES` for compatibility. |
| **Teacher** | Edit | `src/samav/teacher/data_loader.py` | Add `eda_encoder: EncoderName | None = None` to `resolve_encoders_for_mode()` & `resolve_teacher_context()`; fix `_has_embeddings_sentinel()` to check `all(...)` uncentered modalities + per-modality RO fallback in `_load_single_modality_input()`. |
| **Teacher** | Edit | `src/samav/teacher/job_spec.py` | Register `"full_multimodal": (("eeg", "luna"), ("ppg", "normwear2"), ("eda", "edamame"))` in `DVC_REGISTERED_TEACHER_PAIRS`; stage `normalized` + `embeddings` for `eda`; forward `--eda-encoder`. |
| **Teacher** | Edit | `src/samav/teacher/pipeline.py` | Add `eda_encoder: EncoderName = "edamame"` on `TeacherPipelineRequest`; log `teacher_eda_encoder` in `_build_tracking_params_and_metrics()`. |
| **Teacher** | Edit | `src/samav/teacher/verifier.py` | Add `eda_encoder: EncoderName = "edamame"` parameter to `verify_teacher()`. |
| **CLI** | Edit | `src/samav/cli/embed.py` | Add `samav embed eda`, `--format text|json` on `embed {eeg,ppg,eda}`, flatline rows in `_render_audit_table()`, and `--modality eda` in `embed verify`. |
| **CLI** | Edit | `src/samav/cli/norm.py` | Add `--modality eda`, `--eda-encoder`, and `--format text|json` on `norm run`/`verify` (keeping `--modality all` without `--eda-encoder` scoped to `("eeg", "ppg")`). |
| **CLI** | Edit | `src/samav/cli/teacher.py` | Add `--mode full_multimodal`, `--eda-encoder`, `_TEACHER_PRESET_BY_MODE`, and `--format text|json` on `teacher train`/`verify`. |
| **UI** | New | `src/samav/ui/eda_helpers.py` & `src/samav/ui/pages/11_eda_integration.py` | Pure helpers + Page 11 (EDA health/flatline cards, 2D PCA / L2 / dim-std, `mock`-guarded step/1-click runner, EDA Lift Scorecard). |
| **UI** | Edit | `src/samav/ui/app.py`, `normalization_helpers.py`, `teacher_helpers.py`, `pages/08_baseline_normalization.py`, `pages/09_teacher_training.py` | Add Page 11 callout + minimal `"eda"` / `"full_multimodal"` selector parity on Pages 8 and 9. |
| **Scripts** | New | `scripts/audit_deap_eda_polarity.py` | Idempotent CLI (`--data-dir`, `--max-subject-idx`, `--dry-run`, `--format json`) auditing per-subject DEAP EDA SCR/derivative polarity signs to verify the `s01–s22` Geneva resistance cutoff. |
| **MLOps / CI** | Edit | `dvc.yaml`, `.github/workflows/ci.yml` | Add 4 disjoint DVC stages (`--skip-cloud --skip-dvc`) and offline synthetic + remote `--dry-run` CI checks. |
| **Tests** | Edit/New | `tests/test_boundaries.py`, `tests/test_teacher_pipeline.py`, `tests/test_eda_embeddings.py`, `tests/test_full_multimodal_teacher.py`, `tests/test_ui_eda_integration.py`, `tests/fixtures/edamame_golden_output.json` | AST/subprocess isolation, golden UME parity fixture, unit/integration tests, and Streamlit `AppTest` checks. |

### 3.2 Module & Layer Boundary Rules (Updates to `tests/test_boundaries.py`)
- Add `eda_mock.py` and `eda_pipeline.py` to the `torch_free_emb` AST check (forbidding `torch`, `braindecode`, `huggingface_hub`, `safetensors`, `scipy`).
- Verify `eda_edamame.py` and `_adapter_utils.py` have **zero top-level** imports of `torch`, `scipy`, `safetensors`, `huggingface_hub`, or `_edamame_backbone` (all inside function/method bodies).
- Add subprocess `sys.modules` probes verifying importing `samav.embeddings.eda_mock`, `samav.embeddings.eda_pipeline`, `samav.embeddings.eda_edamame`, `samav.ui.eda_helpers`, and `samav.teacher.pipeline` never loads `torch`, `scipy`, `safetensors`, `huggingface_hub`, `boto3`, or `mlflow`.
- Existing AST checks on `src/samav/embeddings/*.py` automatically ban `trust_remote_code`, `weights_only=False`, `transformers`, `hydra`, `mlflow`, `boto3`, `streamlit`, `plotly`, and `typer`.
- Existing AST checks on `src/samav/ui/**/*.py` automatically cover `eda_helpers.py` and `11_eda_integration.py` (forbidding `samav.cli`, `typer`, `hydra`, `omegaconf`, `boto3`, `mlflow`, `torch`, `safetensors`, `braindecode`, `transformers`, and `audit_is_concordant`).

---

## 4. Explicit Data Contracts & Schemas

### 4.1 `src/samav/config/schema.py` Extensions

```python
EncoderName = Literal["luna", "reve", "normwear2", "edamame", "mock"]
EmbeddingModality = Literal["eeg", "ppg", "eda"]
MODALITY_ALLOWED_ENCODERS: Final[dict[EmbeddingModality, frozenset[EncoderName]]] = {
    "eeg": frozenset({"luna", "reve", "mock"}),
    "ppg": frozenset({"normwear2", "mock"}),
    "eda": frozenset({"edamame", "mock"}),
}
TeacherMode = Literal["multimodal", "eeg_only", "full_multimodal"]
TeacherModelName = Literal["multimodal_teacher", "eeg_only_teacher", "full_multimodal_teacher"]
```

**13 New Fields on `EmbeddingsConfig` (all `strict=True`, `allow_inf_nan=False` on floats):**

| Field | Type | Default | Bounds | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `model_in_channels` | `int \| None` | `None` | `ge=1, le=64` | UME stem input channels (`3` for `[mixed, phasic, tonic]`). |
| `model_stem_channels` | `int \| None` | `None` | `ge=1, le=1024` | UME stem conv output channels (`64`). |
| `model_head_channels` | `int \| None` | `None` | `ge=1, le=2048` | UME head conv output channels (`248`). |
| `model_kernel_size` | `int \| None` | `None` | `ge=1, le=31` | UME conv kernel size (`3`). |
| `model_stride` | `int \| None` | `None` | `ge=1, le=16` | UME stem stride (`2`). |
| `model_expand_ratio` | `int \| None` | `None` | `ge=1, le=16` | UME `MBConv1D` expansion ratio (`4`). |
| `model_se_ratio` | `float \| None` | `None` | `gt=0.0, le=1.0, allow_inf_nan=False` | UME SE squeeze ratio (`0.25`). |
| `model_dropout` | `float \| None` | `None` | `ge=0.0, lt=1.0, allow_inf_nan=False` | UME dropout (`0.1`, inactive under `.eval()`). |
| `eda_tonic_cutoff_hz` | `float \| None` | `None` | `gt=0.0, allow_inf_nan=False` | Butterworth low-pass cutoff for tonic SCL (`0.05`). |
| `eda_deap_invert_geneva_resistance` | `bool` | `False` | strict `bool` | Enable `-x` Geneva polarity inversion on real DEAP. |
| `eda_deap_geneva_max_subject_idx` | `int` | `22` | `ge=1, le=512` | Upper bound for Geneva subject IDs (`s01`–`s22`). |
| `max_flatline_ratio` | `float` | `0.50` | `ge=0.0, le=1.0, allow_inf_nan=False` | Max allowed `flatline_ratio` and `flatline_baseline_ratio` for `modality == "eda"`. |
| `weights_sha256` | `str \| None` | `None` | `pattern=r"^[0-9a-f]{64}$"` | Optional pinned SHA-256 content hash of `model.safetensors` (required for `encoder_name == "edamame"`). |

- `EmbeddingsConfig.resolved_expected_channels`: returns `self.expected_channels` when `self.modality in {"ppg", "eda"}` (avoiding legacy `expected_eeg_channels=32` leak).
- **Cross-field invariants (`encoder_name == "edamame"`):**
  - Require all UME architecture fields (`model_in_channels`, `model_stem_channels`, `model_embed_dim`, `model_depth`, `model_head_channels`, `model_kernel_size`, `model_stride`, `model_expand_ratio`, `model_se_ratio`, `model_dropout`, `eda_tonic_cutoff_hz`, `weights_sha256`) to be non-`None`.
  - Require `model_in_channels == 3` and `resolved_expected_channels == 1`.
  - Require `model_stem_channels == model_embed_dim` (UME stem feeds `model_depth` constant-width `MBConv1D` blocks; `64` for UME) and `model_kernel_size % 2 == 1` (odd kernel for symmetric `padding = model_kernel_size // 2`).
  - Require `model_depth >= 1` (`16` for UME), `model_head_channels >= 1` (`248` for UME, matching `head_conv.weight [model_head_channels, model_embed_dim, 1]` and `embedding.weight [embedding_dim, model_head_channels]`), and `embedding_dim >= 1` (`64` for UME, matching `embedding.bias [embedding_dim]`), so `expected_edamame_encoder_specs(cfg)` is uniquely derived from config alone.
  - Require `0.0 < eda_tonic_cutoff_hz < 0.5 * target_sample_rate_hz`.
  - Require `int(model_embed_dim * model_se_ratio) >= 1` (valid SE bottleneck channels; `16` for UME).
- **`TeacherConfig` updates:**
  - `model_name` property maps `"multimodal" -> "multimodal_teacher"`, `"eeg_only" -> "eeg_only_teacher"`, `"full_multimodal" -> "full_multimodal_teacher"`.
  - Replace the R1.2 `"eda"` ban with exact mode-modality bijection:
    - `mode == "eeg_only"` $\iff$ `modalities == ("eeg",)`
    - `mode == "multimodal"` $\iff$ `modalities == ("eeg", "ppg")`
    - `mode == "full_multimodal"` $\iff$ `modalities == ("eeg", "ppg", "eda")`

### 4.2 `src/samav/embeddings/base.py` Contracts

- **`EDAEncoder(Protocol)`:** Identical NumPy-boundary shape to `PPGEncoder` (`metadata()`, `load_weights()`, `preprocess(eda_signals, sample_rate_hz, channel_names)`, `encode_batch(preprocessed_batch, channel_names)`).
- **`SignalEncoder = EEGEncoder | PPGEncoder | EDAEncoder`**; `create_eda_encoder(cfg)` & `create_encoder(cfg)` dispatch `"edamame"` $\rightarrow$ `EdamameEncoder` (lazy import) and `"mock"` $\rightarrow$ `MockEDAEncoder`.
- **`ShardCheckpointMeta` (backward-compatible defaults):**
  ```python
  flatline_window_count: int = Field(default=0, ge=0)
  flatline_baseline_count: int = Field(default=0, ge=0)
  flatline_counted: bool = Field(default=False)
  ```
- **`EmbeddingAuditReport` (backward-compatible defaults for P1-S08/P1-S09 JSONs):**
  ```python
  flatline_window_count: int = Field(default=0, ge=0)
  flatline_baseline_count: int = Field(default=0, ge=0)
  flatline_ratio: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
  flatline_baseline_ratio: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
  ```
- **`compute_encoder_config_hash(cfg)`:** Preserves bit-identical hashes for `eeg` and `ppg` by appending EDA/UME keys **only when `cfg.modality == "eda"`**:
  - Always for `modality == "eda"`: `eda_deap_invert_geneva_resistance`, `eda_deap_geneva_max_subject_idx`.
  - When non-`None` for `modality == "eda"`: `model_in_channels`, `model_stem_channels`, `model_head_channels`, `model_kernel_size`, `model_stride`, `model_expand_ratio`, `model_se_ratio`, `model_dropout`, `eda_tonic_cutoff_hz`, `weights_sha256`.

### 4.3 Persisted Parquet & Audit Schemas
- **EDA Window Embeddings (`data/[synthetic/]embeddings/deap/eda/<enc>/window_embeddings.parquet`):** Exact `P1-S08`/`P1-S09` non-nullable `zstd` schema: `[window_id: int64, subject_id: string, trial_idx: int64, window_idx: int64, emb_0..emb_63: float32]`, sorted ascending by `window_id` (`5,120` rows on full DEAP).
- **EDA Baseline Embeddings (`baseline_embeddings.parquet`):** `[subject_id: string, trial_idx: int64, emb_0..emb_63: float32]`, sorted ascending by `(subject_id, trial_idx)` (`1,280` rows on full DEAP).
- **Normalized EDA (`data/[synthetic/]normalized/deap/eda/<enc>/`):** `fold_stats.parquet` + `normalization_audit.json` (`centered_artifacts_emitted=False`, `fold_calibration_subset="low_arousal_or_neutral_train"`).
- **Full-Multimodal Teacher (`data/[synthetic/]teacher/deap/full_multimodal/`):** Exact `P1-S11` layout (`checkpoints/{loso,lso,bi_disjoint}/fold_*/{best_val,final_epoch}.safetensors`, `oof_predictions.parquet` with `model_name="full_multimodal_teacher"`, `teacher_latents.parquet`, `training_history.parquet`, `teacher_audit.json`).
- **EDA Lift Evaluation (`data/[synthetic/]eval/deap/full_multimodal/`):** Exact `P1-S12` layout (`bootstrap_comparisons.parquet` with `162` rows = `3 protocols × 2 ckpts × 3 targets × 3 refs × 3 metrics`, `concordance_audit.parquet` with `126` rows, `eval_audit.json`).

---

## 5. EDA Signal Physics & Audited `UME` Architecture

### 5.1 Pre-Preprocessing Flatline Measurement & DEAP Geneva Polarity
Inside `_extract_subject_shards()` (`src/samav/embeddings/eeg_pipeline.py`), receiving explicit `is_synthetic: bool`:
1. **DEAP Geneva Polarity Negation:**
   - Helper `_should_invert_deap_geneva_eda(subject_id, dataset_cfg, embeddings_cfg, is_synthetic) -> bool`: returns `True` iff `embeddings_cfg.modality == "eda"`, `embeddings_cfg.eda_deap_invert_geneva_resistance`, `dataset_cfg.name == "deap"`, `not is_synthetic`, and `subject_id` matches `^s(\d+)$` with `1 <= int(match.group(1)) <= embeddings_cfg.eda_deap_geneva_max_subject_idx`.
   - When `True`, negate `signal_arr = -signal_arr` before slicing windows/baselines.
   - Empirical auditability: `scripts/audit_deap_eda_polarity.py` (`--data-dir`, `--max-subject-idx`, `--dry-run`, `--format json`) reports per-subject SCR/derivative sign statistics across canonical DEAP `.npz` files so the `s01–s22` Geneva cutoff is reproducibly auditable without mutating processed data.
2. **Raw Flatline Counting & Legacy Shard Resume:**
   - After stacking `window_batch` `(N_w, C, T_w)` and `baseline_batch` `(N_b, C, T_b)` and **before** calling `encoder.preprocess()`, compute:
     ```python
     win_flatlines = int(np.sum(np.all(np.std(window_batch.astype(np.float64), axis=-1) <= embeddings_cfg.zscore_eps, axis=-1)))
     base_flatlines = int(np.sum(np.all(np.std(baseline_batch.astype(np.float64), axis=-1) <= embeddings_cfg.zscore_eps, axis=-1)))
     ```
   - Persist both counts along with `flatline_counted=True` in `ShardCheckpointMeta` (`shards/<sid>.meta.json`). Across all subjects (both computed and shard-cached), accumulate `total_flatline_windows` and `total_flatline_baselines` and pass them into `evaluate_eeg_embeddings()`.
   - **Legacy shard compatibility (`flatline_counted=False`):** Without changing `encoder_config_hash` (preserving bit-identical hashes), `load_valid_subject_shards()` treats `modality == "eda"` shards with `flatline_counted=False` as stale and recomputes them. For `eeg`/`ppg`, legacy shards with `flatline_counted=False` remain cache-valid and emit a warning noting that legacy shards lacked flatline counts.
3. **Verifier Enforcement (`src/samav/embeddings/verifier.py`):**
   - `evaluate_eeg_embeddings()` accepts `flatline_window_count: int = 0` and `flatline_baseline_count: int = 0`.
   - Computes `flatline_ratio = flatline_window_count / actual_windows` (`0.0` if `actual_windows == 0`) and `flatline_baseline_ratio = flatline_baseline_count / actual_baselines` (`0.0` if `actual_baselines == 0`).
   - Appends an error if `flatline_window_count < 0`, `flatline_window_count > actual_windows`, `flatline_baseline_count < 0`, or `flatline_baseline_count > actual_baselines`.
   - **EDA-only flatline ratio gate (windows AND baselines):** When `embeddings_cfg.modality == "eda"`, appends an error if `flatline_ratio > embeddings_cfg.max_flatline_ratio` **or** `flatline_baseline_ratio > embeddings_cfg.max_flatline_ratio` (bounding 3 s baselines as well, since detached electrodes at trial start directly corrupt calm/neutral baseline calibration). For `eeg`/`ppg`, flatline ratios are informational telemetry only (never newly failing P1-S08/P1-S09 verification).
   - Appends a structured warning if `flatline_window_count > 0` or `flatline_baseline_count > 0`.
   - In `verify_eeg_embeddings()`, forwards `persisted.flatline_window_count` and `persisted.flatline_baseline_count` to `evaluate_eeg_embeddings()`, checks `abs(persisted.flatline_ratio - live_report.flatline_ratio) <= 1e-9` and `abs(persisted.flatline_baseline_ratio - live_report.flatline_baseline_ratio) <= 1e-9`, and deduplicates warnings via `tuple(dict.fromkeys((*persisted.warnings, *live_report.warnings)))`.

### 5.2 Segment-Local 3-Channel `(mixed, phasic, tonic)` Preprocessing (`_adapter_utils.py`)
`decompose_eda_tonic_phasic(z: NDArray[np.float32], *, sample_rate_hz: int, tonic_cutoff_hz: float, order: int = 2) -> NDArray[np.float32]`:
- Validates finite 3D `(B, 1, T)` input, `sample_rate_hz > 0`, and `0.0 < tonic_cutoff_hz < 0.5 * sample_rate_hz`.
- Computes `min_filter_samples = math.ceil(float(sample_rate_hz) / tonic_cutoff_hz)` (`80` samples $= 20\text{ s}$ @ $4\text{ Hz}$).
- If `T >= min_filter_samples`: lazily imports `scipy.signal.butter, sosfiltfilt`, designs `sos = butter(order, tonic_cutoff_hz, btype="lowpass", fs=float(sample_rate_hz), output="sos")`, clamps `padlen = min(3 * (2 * int(sos.shape[0]) + 1), T - 2)` if needed, computes `tonic = sosfiltfilt(sos, z.astype(np.float64), axis=-1, padlen=padlen)`, and `phasic = z - tonic`.
- Else (short baseline segments, e.g., $3\text{ s} = 12$ samples): sets `tonic = np.broadcast_to(np.mean(z, axis=-1, keepdims=True), z.shape)` and `phasic = z - tonic`.
- Concatenates along channel axis `1` in UME's exact channel order `[mixed (z), phasic, tonic]` $\rightarrow$ contiguous finite `float32` `(B, 3, T)`.
- **Accepted Edge Limitation (120-Sample Boundary):** On a $30\text{ s}$ ($120$-sample @ $4\text{ Hz}$) window, an order-2 `0.05 Hz` Butterworth `sosfiltfilt` has a $20\text{ s}$ time constant while clamped `padlen` is ~9 samples ($2.25\text{ s}$), producing mild edge attenuation on non-stationary ramps/steps. This is accepted to remain strictly segment-local (zero cross-window leakage); exact alignment with UME's channel order, cutoff, and filter order is confirmed during the mandatory build-time parity gate (§2), and unit tests bound step/ramp edge error.

### 5.3 Audited Pure-PyTorch `EfficientNetContrastive` (`_edamame_backbone.py`) & `EdamameEncoder` (`eda_edamame.py`)
- `_edamame_backbone.py` mirrors `_normwear2_backbone.py`:
  - Uses `if TYPE_CHECKING: class _ModuleBase: ... else: _ModuleBase = nn.Module` for strict `mypy` compatibility without `# type: ignore`.
  - `_MBConv1D` (baseline hypothesis to be confirmed by the mandatory §2 parity gate; update stride/residual rule before build completion if upstream UME differs, e.g. block-0 `stride=2`): `expand_conv (Conv1d(C, C*expand, 1, bias=False))` $\rightarrow$ `expand_bn` $\rightarrow$ `SiLU` $\rightarrow$ `depthwise_conv (Conv1d(C*expand, C*expand, k, stride=1, padding=k//2, groups=C*expand, bias=False))` $\rightarrow$ `depthwise_bn` $\rightarrow$ `SiLU` $\rightarrow$ Squeeze-and-Excitation (`AdaptiveAvgPool1d(1)` $\rightarrow$ `se_conv1` $\rightarrow$ `SiLU` $\rightarrow$ `se_conv2` $\rightarrow$ `Sigmoid` $\rightarrow$ scale) $\rightarrow$ `project_conv (Conv1d(C*expand, C, 1, bias=False))` $\rightarrow$ `project_bn` $\rightarrow$ residual `+ x` (when `stride == 1 and in_ch == out_ch`).
  - `EfficientNetContrastive`: `stem_conv (Conv1d(3, 64, k=3, stride=2, padding=1, bias=False))` $\rightarrow$ `stem_bn` $\rightarrow$ `SiLU` $\rightarrow$ `mbconv_blocks` (`nn.ModuleList` of `16` `_MBConv1D`) $\rightarrow$ `head_conv (Conv1d(64, 248, 1, bias=False))` $\rightarrow$ `head_bn` $\rightarrow$ `SiLU` $\rightarrow$ `AdaptiveAvgPool1d(1)` $\rightarrow$ flatten $\rightarrow$ `Dropout(p)` $\rightarrow$ `embedding (Linear(248, 64, bias=True))`.
- `expected_edamame_encoder_keys(cfg)` and `expected_edamame_encoder_specs(cfg)` in `_adapter_utils.py` return the exact `366` tensor names and `{key: (shape, dtype)}` inventory derived solely from `EmbeddingsConfig`. `EdamameEncoder.load_weights()` downloads `model.safetensors` at the pinned 40-char SHA via `hf_hub_download()`, verifies its SHA-256 content hash against `cfg.weights_sha256`, verifies exact tensor keys, shapes, and dtypes against `expected_edamame_encoder_specs(cfg)` before/within `load_safetensors_backbone()`, sets `.eval()` + `requires_grad_(False)`, and resolves device/AMP via `resolve_torch_device_and_amp()`.
- **`EdamameEncoder.encode_batch(preprocessed_batch, channel_names)`:** Validates `len(channel_names) == 1` and validates `preprocessed_batch` directly as finite `float32` 3D `(B, cfg.model_in_channels=3, T >= 8)` (not `validate_signal_batch`, which checks `len(channel_names) == arr.shape[1]`), runs under `torch.inference_mode()` + `torch.autocast`, returns contiguous finite `float32` `(B, 64)`.

### 5.4 Pure-NumPy `MockEDAEncoder` (`eda_mock.py`)
- Zero `torch`, `scipy`, `safetensors`, or `huggingface_hub` imports.
- Seed `_EDA_MOCK_PROJECTION_SEED = 0x5A4D4544`; deterministic non-zero bias vector `bias = unit_vec * 0.1` seeded from `_EDA_MOCK_PROJECTION_SEED ^ 0xB1A5` added to `feats @ proj`, guaranteeing finite non-zero embeddings (`L2 norm >= 0.1 >> min_l2_norm_eps = 1e-6`) even for all-zero flatline windows while preserving non-collapsed variance across non-flatline segments.

---

## 6. Pipeline, Teacher, CLI, UI, DVC & MLflow Integration

### 6.1 Teacher Multi-Uncentered-Modality & Remote Staging (`src/samav/teacher/`)
- **`data_loader.py`:**
  - `resolve_encoders_for_mode(teacher_cfg, *, eeg_encoder, ppg_encoder, eda_encoder=None)`: validates `eda_encoder` against `MODALITY_ALLOWED_ENCODERS["eda"]` when `"eda" in teacher_cfg.modalities` (raising `TeacherError` if `None` or invalid).
  - `_has_embeddings_sentinel(candidate, encoders_by_modality, norm_cfg)`: identifies uncentered modalities (`not norm_cfg.for_modality(m).apply_subject_baseline_centering`) and returns `all((candidate / m / encoders_by_modality[m] / WINDOW_EMBEDDINGS_FILENAME).is_file() for m in uncentered)` (returning `True` if `uncentered` is empty).
  - Per-modality RO fallback in `_load_single_modality_input()`: if `not norm_audit.centered_artifacts_emitted`, checks local `dirs.embeddings_root / modality / encoder_name / WINDOW_EMBEDDINGS_FILENAME` first, and if absent (non-synthetic with `$SAMAV_COLAB_CACHE_RO` set), checks `ro_root / emb_sub / dataset / modality / encoder_name / WINDOW_EMBEDDINGS_FILENAME` (rejecting symlinks) before raising `TeacherError`.
- **`job_spec.py`:**
  - `DVC_REGISTERED_TEACHER_PAIRS["full_multimodal"] = (("eeg", "luna"), ("ppg", "normwear2"), ("eda", "edamame"))`.
  - `_build_remote_dvc_paths()` stages both `f"{norm_sub}/{dataset}/eda/{eda_enc}"` and `f"{emb_sub}/{dataset}/eda/{eda_enc}"` when `"eda" in encoders_by_mod`.
  - `_build_remote_command()` appends `--eda-encoder <eda_enc>` when `"eda" in encoders_by_mod`.
- **`pipeline.py`:** `_build_tracking_params_and_metrics()` adds `params["teacher_eda_encoder"] = report.modality_provenance["eda"].encoder_name` when `"eda" in report.modality_provenance` (`8` total `RunBundle.params` keys).

### 6.2 CLI Extensions (`embed.py`, `norm.py`, `teacher.py`)
- **`samav embed eda <dataset>`:** Full flag parity with `embed eeg`/`embed ppg`, default `--encoder edamame`, plus `--format text|json` added across `embed {eeg,ppg,eda}` (in JSON mode, outputs `EmbeddingAuditReport`, `ComputeSubmitResult`, `NotebookExportResult`, or dry-run plan JSON; on `SamavError`, prints `{"passed": false, "errors": [...]}` and exits `1`). `_render_audit_table()` adds a `Flatlines (W / B)` row showing `{flatline_window_count} ({flatline_ratio:.1%}) / {flatline_baseline_count} ({flatline_baseline_ratio:.1%})`. `embed verify` adds `--modality eda` (`_DEFAULT_ENCODER_BY_MODALITY["eda"] = "edamame"`).
- **`samav norm run/verify <dataset>`:** `ModalityChoice = Literal["eeg", "ppg", "eda", "all"]`; adds `--eda-encoder: EncoderName | None = None` (defaults to `"edamame"` when `--modality eda`; when `--modality all` and `--eda-encoder is None`, targets `("eeg", "ppg")`; when `--modality all --eda-encoder <enc>`, targets `("eeg", "ppg", "eda")`); adds `--format text|json` to `norm run` (matching `norm verify`).
- **`samav teacher train/verify <dataset>`:** `CliTeacherMode = Literal["multimodal", "eeg_only", "full_multimodal", "all"]`; `_TEACHER_PRESET_BY_MODE = {"multimodal": "default", "eeg_only": "eeg_only", "full_multimodal": "full_multimodal"}`; adds `--eda-encoder: EncoderName | None = None` (defaults to `"edamame"` when `--mode full_multimodal`; `--mode all` runs `R1_2_TEACHER_MODES` if `--eda-encoder is None` else `ALL_TEACHER_MODES`); adds `--format text|json` to `teacher train` (matching `teacher verify`).

### 6.3 SAMAV Workbench UI — Page 11 (`11_eda_integration.py` & `eda_helpers.py`) + Pages 8/9 Parity
- **Namespaced Session State Keys (`eda_int_*`):** `eda_int_dataset`, `eda_int_synthetic`, `eda_int_step_scope`, `eda_int_eda_encoder`, `eda_int_eeg_encoder`, `eda_int_ppg_encoder`, `eda_int_trainer`, `eda_int_backend`, `eda_int_n_bootstrap`, `eda_int_dry_run`, `eda_int_force`, `eda_int_skip_cloud`, `eda_int_prev_context`, `eda_int_last_banner`, `eda_int_last_error`.
- **Stale Banner Reset:** Changing `(dataset, synthetic, step_scope, eda_encoder, backend)` clears `eda_int_last_banner` and `eda_int_last_error` and updates `eda_int_dry_run = default_dry_run_for_backend(backend)` without resetting unrelated user toggles.
- **Caching & Corrupt-vs-Missing Handling:** `@st.cache_data(max_entries=..., ttl=60, show_spinner=False)` keyed on `lstat()` `StatToken` tuples across all 4 stage roots (`embeddings/eda`, `normalized/eda`, `teacher/full_multimodal`, `eval/full_multimodal`). Missing files render `st.info` with copyable CLI commands; symlinked, corrupt JSON, or hash-drifted artifacts render `st.error` (never swallowed).
- **Local Execution Guards:** `check_eda_local_execution_policy()` restricts local in-process EDA extraction to `eda_encoder == "mock"` (probing `("torch", "huggingface_hub", "safetensors", "scipy")` via `importlib.util.find_spec` without importing them), guards local `trainer == "torch"` via `check_local_torch_availability()`, locks `skip_cloud=True` in synthetic mode or when `SAMAV_SKIP_CLOUD=1`, and blocks the 4-step end-to-end scope on remote backends (`colab`/`aws_spot`).
- **Diagnostics & EDA Lift Scorecard:** Reuses `compute_pca_2d`, `build_norm_figure`, `build_dim_std_figure` (`eeg_embeddings_helpers.py`) and `load_eval_artifacts`, `build_bootstrap_forest_figure` (`eval_helpers.py`, defaulting Reference Model to `multimodal_teacher`), plus dedicated Marginal EDA Lift KPI cards ($\Delta_{\text{AUROC}}$ and 95% CIs across `arousal`, `valence`, `stress` and `loso`/`lso`/`bi_disjoint`).
- **Minimal Pages 8 & 9 Parity:** Add `"eda"` to `_MODALITY_OPTIONS` on Page 8 (`08_baseline_normalization.py`, `normalization_helpers.py`) and `"full_multimodal"` + `EDA encoder` selector to Page 9 (`09_teacher_training.py`, `teacher_helpers.py`).

### 6.4 Disjoint `dvc.yaml` Stages & MLflow Tracking
Add 4 disjoint leaf stages to `dvc.yaml` (all with `--skip-cloud --skip-dvc`; all root folders `data/embeddings/`, `data/normalized/`, `data/teacher/`, `data/eval/` are already present in `.gitignore`):
1. `embed_eda_edamame`
   - `deps`: `configs/embeddings/_eda_base.yaml`, `configs/embeddings/eda_edamame.yaml`, `src/samav/embeddings`, `data/processed/deap/manifest.parquet`, `data/processed/deap/signals`
   - `outs`: `data/embeddings/deap/eda/edamame`
2. `normalize_deap_eda`
   - `deps`: `configs/normalization/default.yaml`, `src/samav/normalization`, `data/processed/deap/manifest.parquet`, `data/embeddings/deap/eda/edamame`, `data/splits/deap`
   - `outs`: `data/normalized/deap/eda/edamame`
3. `train_teacher_deap_full_multimodal`
   - `deps`: `configs/teacher/full_multimodal.yaml`, `src/samav/teacher`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, `data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`, `data/normalized/deap/eda/edamame`, `data/embeddings/deap/ppg/normwear2`, `data/embeddings/deap/eda/edamame`
   - `outs`: `data/teacher/deap/full_multimodal`
4. `eval_deap_r1_3` (mirroring `eval_deap_r1_2` so it waits for both R1.2 reference teachers and R1.3 candidate)
   - `deps`: `configs/eval/default.yaml`, `configs/eval/full_multimodal.yaml`, `src/samav/eval`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, `data/baselines/deap`, `data/teacher/deap/full_multimodal`, `data/teacher/deap/multimodal`, `data/teacher/deap/eeg_only`
   - `outs`: `data/eval/deap/full_multimodal`

Both `_emit_mlflow_tracking()` and `_emit_run_bundle_file()` in `eeg_pipeline.py` log `flatline_window_count`, `flatline_baseline_count`, `flatline_ratio`, and `flatline_baseline_ratio` alongside existing embedding metrics.

---

## 7. Security, Concurrency, Bounds & Zero-Manual-Lookup Check

- **Concurrency & Atomic Commit:** Reuses `pipeline_lock(..., warnings=lock_warnings, error_cls=EmbeddingError)` (`.embed.lock`) and `.teacher.lock`; stages Parquet outputs to `.staging_*`, runs full verification before `os.replace()`, writes `embedding_audit.json` / `teacher_audit.json` last as commit marker, and cleans staging files in `finally:`.
- **Path & Serialization Safety:** Rejects symlinks on all inputs/outputs/locks/shards, enforces `is_relative_to(processed_dir)`, enforces `max_npz_bytes` (`200 MiB`), `max_parquet_bytes` (`256 MiB`), `max_audit_json_bytes` (`1 MiB` / `4 MiB`), `max_checkpoint_bytes` (`32 MiB`), `max_bundle_bytes` (`256 MiB`), `allow_pickle=False` on `.npz`, and `.safetensors`-only weight loading (zero `pickle`/`torch.load`/`trust_remote_code`).
- **Numeric & Type Safety:** Strict Pydantic v2 (`strict=True`, `extra="forbid"`, `allow_inf_nan=False` on all new float fields); rejects `bool`-as-`int` and `NaN`/`Inf` on all raw waveforms, preprocessed tensors, embeddings, and audit metrics.
- **Zero-Manual-Lookup Check:** P1-S13 introduces no new infrastructure resources or remote `.env` edits. Remote Colab/AWS Spot execution resolves compute profiles, S3/DVC targets, and Colab Drive cache paths automatically through existing `samav embed eda` / `samav teacher train` / `samav compute` CLIs with `--dry-run` support.

---

## 8. Test Plan & Verification Gates

### 8.1 Automated Offline Test Suite (`tests/`)
1. **`tests/test_eda_embeddings.py` (New):**
   - `EmbeddingsConfig` validation for `eda_edamame.yaml` & `eda_mock.yaml`, invalid `eda_tonic_cutoff_hz >= Nyquist`, `model_in_channels != 3`, `model_stem_channels != model_embed_dim`, even `model_kernel_size`, invalid `weights_sha256`, `allow_inf_nan=False`, and bit-identical `compute_encoder_config_hash()` regression check on existing `eeg_luna`/`eeg_reve`/`ppg_normwear2`.
   - `MockEDAEncoder` extraction on synthetic DEAP (`4` subjects), 5-gate `verify_embeddings()`, shard-cached resume (`skipped_subjects == 4`) preserving exact `flatline_window_count` / `flatline_baseline_count`, legacy `.meta.json` (missing `flatline_*` / `flatline_counted=False`) regression test verifying EDA recomputes while EEG/PPG preserves cache validity without failing verification, and read-only `verify_embeddings()` catching tampered `flatline_ratio` and `flatline_ratio > max_flatline_ratio` or `flatline_baseline_ratio > max_flatline_ratio` (EDA-only).
   - All-zero flatline window and baseline injection confirming zero `NaN`/`Inf`, `L2 norm > min_l2_norm_eps`, warning emission (deduplicated on verify), and `RunBundle.metrics` flatline logging.
   - DEAP Geneva polarity negation unit test (`s01`–`s22` negated when `not is_synthetic`, `s23`–`s32` unchanged, synthetic `s01`–`s04` unchanged, custom `eda_deap_geneva_max_subject_idx` honored) plus `scripts/audit_deap_eda_polarity.py` `--dry-run` & synthetic polarity sign report test.
   - `decompose_eda_tonic_phasic()` tests for $30\text{ s}$ (`120`-sample) SOS split (including ramp/step + phasic sinusoid edge-error bound) and $3\text{ s}$ (`12`-sample) short-baseline `mean(z)` fallback.
   - Synthetic `safetensors` (`366` tensors) round-trip + committed golden fixture (`tests/fixtures/edamame_golden_output.json`) test for `_edamame_backbone.py` + `EdamameEncoder` (`pytest.importorskip("torch")`) verifying `(B, 3, 120)` & `(B, 3, 12)` forward passes, exact `expected_edamame_encoder_specs(cfg)` key/shape/dtype check, `weights_sha256` mismatch rejection, and rejection of missing/unexpected/wrong-shape keys.
   - CLI tests for `samav embed eda` (`--dry-run`, `--format json`, remote `colab`/`aws_spot` `--dry-run`, `--export-notebook --dry-run`) and `samav embed verify --modality eda`.
2. **`tests/test_full_multimodal_teacher.py` (New):**
   - `samav norm run/verify --modality eda --eda-encoder mock --synthetic` + backward-compatible `--modality all` (without and with `--eda-encoder`).
   - End-to-end synthetic 3-modality `full_multimodal` Teacher training (`trainer="mock"` + optional `trainer="torch"` via `pytest.importorskip("torch")`), 5-gate `verify_teacher()`, `teacher_eda_encoder` in `RunBundle.params`, and `DVC_REGISTERED_TEACHER_PAIRS["full_multimodal"]` + dual `normalized`+`embeddings` staging in `build_remote_teacher_job_spec()`.
   - Multi-uncentered-modality `$SAMAV_COLAB_CACHE_RO` split-tree test (e.g., `ppg` local + `eda` in RO cache) verifying `_has_embeddings_sentinel()` and per-modality RO fallback.
   - Zero-edit **P1-S12** lift evaluation (`samav eval run/verify deap --candidate-mode full_multimodal --synthetic -o eval.n_bootstrap=200`) asserting `162` bootstrap rows, `126` concordance rows, exact schema/canonical sort, deterministic seed & `eval verify` recomputation consistency (`report.passed == True`, `len(errors) == 0`), and explicitly **not** asserting `report.gate1_overall_passed == True` (scientific lift is not guaranteed on synthetic mock embeddings).
3. **`tests/test_teacher_pipeline.py` (Updated):**
   - Update `test_teacher_config_rejects_eda_and_invalid_modality_pairs()` to assert `full_multimodal` requires `("eeg", "ppg", "eda")` and rejects mismatched mode/modality pairs.
   - Extend `test_teacher_config_invariants_and_max_run_params_budget()` to include `eda_edamame`, `eda_mock`, and `full_multimodal` asserting `len(flat) + 8 <= MAX_RUN_PARAMS`.
4. **`tests/test_ui_eda_integration.py` (New):**
   - Pure helper unit tests (`eda_helpers.py`: `StatToken`, CLI formatters, `mock`-only local policy, marginal EDA lift KPI extraction) + Streamlit `AppTest` checks for empty state (`st.info`), corrupt/symlinked audit (`st.error`), and populated synthetic dashboard on `11_eda_integration.py`.
5. **`tests/test_boundaries.py` & `tests/test_repo_hygiene.py` (Updated):**
   - AST + subprocess probes for `eda_mock.py`, `eda_pipeline.py`, `eda_edamame.py`, `eda_helpers.py`, and `11_eda_integration.py`; disjoint `dvc.yaml` validation.

### 8.2 Exact CI Quality-Gate & Smoke Commands (Verbatim from `.github/workflows/ci.yml`)

```bash
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
```

Plus the new synthetic + hermetic remote `--dry-run` CI steps added to `.github/workflows/ci.yml`:

```bash
# Synthetic EDA embedding + hermetic remote dry-runs
uv run samav embed eda deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed verify deap --modality eda --encoder mock --synthetic --skip-dvc
SMOKE_TMP_DIR="$(mktemp -d)"
uv run samav embed eda deap --encoder edamame --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav embed eda deap --encoder edamame --backend colab --export-notebook --dry-run --data-dir "${SMOKE_TMP_DIR}" --out-dir "${SMOKE_TMP_DIR}/nb" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav embed eda deap --encoder edamame --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
rm -rf "${SMOKE_TMP_DIR}"

# Synthetic EDA normalization + Full-Multimodal Teacher + P1-S12 Lift Eval
uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --skip-cloud --skip-dvc
uv run samav norm verify deap --modality eda --eda-encoder mock --synthetic --skip-dvc
uv run samav teacher train deap --mode full_multimodal --trainer mock --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav teacher verify deap --mode full_multimodal --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --skip-dvc
SMOKE_TMP_DIR="$(mktemp -d)"
uv run samav teacher train deap --mode full_multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav teacher train deap --mode full_multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend colab --export-notebook --dry-run --data-dir "${SMOKE_TMP_DIR}" --out-dir "${SMOKE_TMP_DIR}/nb" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav teacher train deap --mode full_multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
rm -rf "${SMOKE_TMP_DIR}"
uv run samav eval run deap --candidate-mode full_multimodal --synthetic --skip-cloud --skip-dvc -o eval.n_bootstrap=200
uv run samav eval verify deap --candidate-mode full_multimodal --synthetic --skip-dvc -o eval.n_bootstrap=200
```
