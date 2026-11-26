# Diabetic Retinopathy Classification — Project Checkpoint

**Saved At:** `2026-11-25 00:11 +03:00`  
**Workspace:** `c:\Users\iremnur\Downloads\Dataset from fundus images for the study of diabetic retinopathy_V03`  
**Status:** Safely paused after repairing `pandas` and `matplotlib` in `~/venvs/dr_tf_gpu`. `tensorflow[and-cuda]` installation and GPU verification are pending. No model training has been started, and all original dataset files and split CSVs are intact.

---

## 1. Completed Tasks & Saved Artifacts

### A. Initial Exploratory Data Analysis (EDA)
- **Script:** `eda_diabetic_retinopathy.py`
- **Outputs (`eda_outputs/`):** `eda_report.md`, `eda_summary.json`, `dataset_metadata.csv`, `class_distribution_7class.csv`, `class_distribution_3class.csv`, `seven_class_distribution.png`, `three_class_distribution.png`, `image_properties.png`
- **Verified Findings:**
  - `Annotations of the classifications.xlsx` (`Hoja1`, 1,437 rows × 3 columns: `Image`, `Format`, `Status`) matches all **1,437** JPEG RGB images on disk with **0** missing files, **0** mismatches, **0** corrupted images, and **0** exact SHA-256 duplicates.
  - Dominant resolution: `2124×2056` (1,412 images; others: `1444×1444` [20], `4288×2848` [3], `1062×1029` [1], `1052×1028` [1]).
  - 7-class counts: `No DR signs` (711), `Mild (or early) NPDR` (6), `Moderate NPDR` (110), `Severe NPDR` (210), `Very Severe NPDR` (139), `PDR` (116), `Advanced PDR` (145).
  - 3-class mapping: `Healthy` (`0`, 711), `NPDR` (`1`, 465), `PDR` (`2`, 261).

### B. Stratified Duplicate-Aware Dataset Split (70% / 15% / 15%, `random_state=42`)
- **Script:** `split_dataset.py`
- **Split CSVs:** `train.csv` (1,004 rows), `validation.csv` (216 rows), `test.csv` (217 rows)
- **Outputs (`eda_outputs/`):** `split_report.md`, `split_summary.json`, `split_distribution.png`
- **Class Distributions:**
  - `train.csv`: Healthy 498 (49.60%), NPDR 325 (32.37%), PDR 181 (18.03%)
  - `validation.csv`: Healthy 106 (49.07%), NPDR 70 (32.41%), PDR 40 (18.52%)
  - `test.csv`: Healthy 107 (49.31%), NPDR 70 (32.26%), PDR 40 (18.43%)
- **Duplicate & Leakage Notes:**
  - Pixel comparison (`64×64` RGB `MAE < 0.5`) identified 78 visually identical re-encoded JPEG pairs (72 clusters, 147 images). Splitting was performed at the cluster level (`duplicate_group_id`), guaranteeing **0 duplicate leakage across splits**.
  - 12 duplicate clusters have conflicting 3-class labels across duplicate files (flagged with `has_cross_class_conflict=True` in the CSVs and listed in `eda_outputs/split_report.md`).
  - **Patient-level leakage caveat:** No patient ID, subject ID, eye laterality, or visit metadata exists in the Excel sheet, filenames, or EXIF tags; therefore, patient-level leakage across splits cannot be ruled out.

### C. Hardware & Windows Environment Audit
- **Windows Python:** `3.13.3` (`C:\Users\iremnur\AppData\Local\Programs\Python\Python313\python.exe`) — untouched (`pandas 2.2.3`, `scikit-learn 1.9.1`, `numpy 2.2.5`, `Pillow 11.2.1`; no TensorFlow).
- **Hardware:** Intel Core i5-10200H (4C/8T), 7.79 GB system RAM, NVIDIA GeForce GTX 1650 Ti (4,096 MiB VRAM, Driver `572.16`, CUDA `12.8`).
- **Recommended Baseline Config for EfficientNetB0:** `224 × 224 × 3` input resolution, `batch_size = 16` on GPU (reduce to `8` if fine-tuning hits 4 GB VRAM limits; avoid in-memory `.cache()`).

---

## 2. WSL2 (`Ubuntu-24.04`) & Virtual Environment Status

- **WSL2 OS / Python:** Ubuntu 24.04, Python `3.12.3`, system Python untouched.
- **Virtual Environment Path:** `~/venvs/dr_tf_gpu` (created with `--without-pip`, bootstrapped `pip 26.3`).
- **GPU Visibility in WSL2:** Verified via `nvidia-smi` — `NVIDIA GeForce GTX 1650 Ti` (4096 MiB VRAM, CUDA `12.8`).
- **WSL2 Resources (at checkpoint):** `3.7 GiB` RAM (`3.2 GiB` available), `1.0 GiB` Swap, `954 GB` free disk on `/`; Windows free RAM `2.62 / 7.79 GB`.
- **Active Processes:** No `pip` or training processes running; workflow stopped cleanly before starting `tensorflow[and-cuda]` installation.

### Installed Packages in `~/venvs/dr_tf_gpu` (`pip check` + Import Verification Passed)
| Package | Version | Import Status | Notes |
| :--- | :--- | :--- | :--- |
| `pip` | `26.3` | OK | — |
| `numpy` | `2.5.5` | OK | Imports cleanly |
| `scipy` | `1.18.1` | OK | Imports cleanly |
| `pillow` | `13.0.0` | OK | Imports cleanly |
| `pandas` | `3.1.1` | **OK (Repaired)** | Reinstalled with `--force-reinstall --no-deps`; imports cleanly |
| `matplotlib` | `3.11.2` | **OK (Repaired)** | Reinstalled with `--force-reinstall --no-deps`; imports cleanly |
| `scikit-learn` | `1.9.1` | **OK** | Imports cleanly (`pip check`: `No broken requirements found.`) |
| Other deps (`cloudpickle 3.1.3`, `contourpy 1.4.0`, `cycler 0.12.1`, `fonttools 4.68.0`, `joblib 1.6.0`, `kiwisolver 1.5.1`, `narwhals 2.29.0`, `packaging 26.4`, `pyparsing 3.3.3`, `python-dateutil 4.0.0`, `threadpoolctl 3.8.0`, `tzdata 2026.6`) | Listed above | OK | Dependency consistency verified by `pip check` |
| **`tensorflow[and-cuda]`** | **Not installed** | **Pending** | Intentionally deferred; not started yet |

---

## 3. Pending Tasks

1. **Install `tensorflow[and-cuda]` in `~/venvs/dr_tf_gpu`** using `--no-cache-dir` (ensure ~2.5–3 GB free Windows RAM first).
2. **Verify TensorFlow GPU detection** in WSL2 (`tf.__version__`, `tf.test.is_built_with_cuda()`, `tf.config.list_physical_devices('GPU')`).
3. **Build and run the first EfficientNetB0 baseline classification experiment** (`224×224`, `batch_size=16`, using `train.csv` / `validation.csv` / `test.csv`).

---

## 4. Exact Commands to Resume

Run these commands from **PowerShell** (or run the inner commands directly inside a **WSL2 Ubuntu-24.04** terminal):

### Step 1 — Check Windows Free RAM & Enter WSL2
```powershell
$os = Get-CimInstance Win32_OperatingSystem
"Free RAM (GB): $([math]::Round($os.FreePhysicalMemory / 1MB, 2)) / $([math]::Round($os.TotalVisibleMemorySize / 1MB, 2))"
wsl -d Ubuntu-24.04
```

### Step 2 — Install `tensorflow[and-cuda]` in `~/venvs/dr_tf_gpu`
```bash
source ~/venvs/dr_tf_gpu/bin/activate
pip install --no-cache-dir --retries 10 --timeout 120 'tensorflow[and-cuda]'
```

### Step 3 — Verify TensorFlow GPU Detection (No Model Training)
```bash
python -c "import tensorflow as tf; print('TF:', tf.__version__, 'CUDA:', tf.test.is_built_with_cuda(), 'GPUs:', tf.config.list_physical_devices('GPU'))"
```

### Step 4 — Navigate to the Project Folder Inside WSL2
```bash
cd "/mnt/c/Users/iremnur/Downloads/Dataset from fundus images for the study of diabetic retinopathy_V03"
ls -la train.csv validation.csv test.csv
```
