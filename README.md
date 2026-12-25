# lab-feet

Let the lab agent *walk on its own feet*: big models teach small ones, small ones get quantized, and they run on a cheap board next to the bench.

## Where it fits

In the lab agent on [yaniguan.github.io](https://yaniguan.github.io/auto-lab/), the feet are Layer `L0 · Edge Distillation & Quantized Runtime`: cloud GPUs run only in short bursts, while compact quantized models execute locally beside wet-lab instruments. This repo provides distillation, post-training quantization, and fail-closed edge runtimes (`src/lab_feet/` and `demo/distill_quantize.py`): hybrid $T^2$-scaled KL divergence + cross-entropy vs same-trainer CE controls, `int8` (`W8A8`) and packed two's-complement `4-bit` (`W4A8`) quantization, Walsh-Hadamard (`WHT`) outlier rotation + Cholesky `GPTQ-lite` error compensation, a `39.1k`-parameter 1D Residual Spectral Conv/MLP backbone (`SpectralResNet1D`), freestanding C99 `.h` and ONNX `opset >= 21` (`qdq` & `qlinear`) exporters, `LFT1` flat binary serialization, and $SO(3)$-equivariant scalar channel quantization.

## Quickstart & CLI

```bash
pip install -e ".[dev,edge]"

# Run 10-seed digits comparison + seed-0 latency report + synthetic toy benchmarks
python demo/distill_quantize.py --seeds 10 --assert-thresholds --export-bin reports/student_4bit.lft1 --json-out reports/benchmark.json

# Inspect serialized LFT1 binary container, export C99 header, or export ONNX qdq/qlinear graphs
lab-feet inspect-binary reports/student_4bit.lft1
lab-feet export-c-header reports/student_4bit.lft1 -o reports/student_4bit.h
lab-feet export-onnx reports/student_4bit.lft1 -o reports/student_4bit_qlinear.onnx --mode qlinear
lab-feet export-schema

# List, live-probe, or fetch SHA-256-pinned open edge sensor & 1D spectral datasets into gitignored data/
python scripts/fetch_open_datasets.py --list
python scripts/fetch_open_datasets.py --verify-urls
python scripts/fetch_open_datasets.py --dataset uci_gas_sensor_drift --smoke-distill --smoke-drift

# Run Wave 8 GPU/CPU multi-scale spectral teacher + feature-aligned KD + WHT+GPTQ W4A8 + ONNX qlinear
python scripts/train_real10_gpu.py --smoke
python scripts/train_real10_gpu.py --device cuda --seeds 0,1,2 --json-out benchmarks/results/wave8_real10_gpu.json

# Run offline unit & regression test suite
pytest
```

## Distillation, Quantization & Edge Runtime Benchmark

### 1. 10-Seed `scikit-learn` Digits Comparison (`--seeds 10`, Split-and-Init Seeds `0..9`)

Each seed `s in 0..9` independently splits `scikit-learn` digits (`1,797` `8x8` images, `64` features) stratified into `train=1,068`, `val=189`, and `test=540` (`StandardScaler` fit strictly on `train`; `val` used for checkpoint selection and quantization calibration) and initializes all networks (`T = 4.0`, `alpha = 0.25`, `240` Adam epochs):

| Model | Params | Weight Bytes | Val Acc (`mean +- std`) | Test Acc (`mean +- std`) | Test Range (`seeds 0..9`) |
|---|---:|---:|---:|---:|---:|
| `teacher (256,256) fp32` | 85,002 | 340,008 B | `0.9825 +- 0.0095` | `0.9774 +- 0.0046` | `[0.9704, 0.9870]` |
| `sklearn MLPClassifier hard-label` | 2,410 | 9,640 B | `0.9741 +- 0.0135` | `0.9700 +- 0.0076` | `[0.9611, 0.9852]` |
| `student same-trainer CE fp32` (`alpha=1.0`) | 2,410 | 9,640 B | `0.9831 +- 0.0094` | `0.9756 +- 0.0057` | `[0.9630, 0.9833]` |
| `student hybrid KL(T^2)+CE fp32` (`alpha=0.25`) | 2,410 | 9,640 B | `0.9852 +- 0.0074` | `0.9748 +- 0.0049` | `[0.9667, 0.9852]` |
| `student KL int8 W8A8 (int32)` | 2,410 | 2,544 B | `0.9847 +- 0.0076` | `0.9750 +- 0.0048` | `[0.9667, 0.9852]` |
| `student KL 4-bit W4A8 (int32)` | 2,410 | 1,520 B | `0.9799 +- 0.0088` | `0.9744 +- 0.0045` | `[0.9685, 0.9833]` |
| `student KL 4-bit WHT+GPTQ W4A8 (int32)` | 2,410 | 1,520 B | `0.9825 +- 0.0089` | `0.9739 +- 0.0048` | `[0.9667, 0.9833]` |

- **Same-trainer `CE` control (`#37`)**: Most of the gap over `sklearn MLPClassifier hard-label` (`0.9700`) comes from mini-batch Adam + validation checkpoint selection (`student same-trainer CE fp32` reaches `0.9756 +- 0.0057`). Against that matched same-trainer `CE` control, hybrid `KL(T^2)+CE` (`0.9748 +- 0.0049`) records **`5 / 0 / 5` (`win / tie / loss`)** over 10 split-and-init seeds (`mean diff = -0.0007`).
- **Seed-0 reference & timing honesty (`demo/output.txt`)**: On `seed 0` alone, `student hybrid KL(T^2)+CE fp32` reaches `0.9852` test accuracy (vs `0.9815` same-trainer `CE` and `0.9778` teacher), `student KL 4-bit W4A8 (int32)` and `WHT+GPTQ W4A8 (int32)` reach `0.9833`, and `student KL 4-bit C99 fixed-point (int32)` reaches `0.9852` (`1,520 B` payload + `64 B` `LFT1` header = `1,584 B`). Dequantized float32 accuracy checks are explicitly labeled `(dequantized fp32 timing)` (`~9–12 us` in BLAS fp32), whereas Python/NumPy integer `W8A8` / `W4A8` / `C99` simulation rows report true unvectorized Python integer simulation times (`~109–476 us`; freestanding compiled C99 / ONNX Runtime `MatMulInteger` kernels are exported via `export-c-header` and `export-onnx --mode qlinear`, verified to `>= 0.99` top-1 C99 parity in Ubuntu CI `#34`).
- **Synthetic toy benchmarks**: `demo/distill_quantize.py` also includes two explicitly **synthetic** sanity tasks: a 6-class 48-feature `i.i.d.` Gaussian 2-layer oracle classification task (`run_wetlab_acoustic_benchmark`) and a synthetic 8-D linear subspace in $\mathbb{R}^{320}$ `MLPRegressor` autoencoder (`run_autoencoder_compression_benchmark`, `470,304 B -> 65,088 B`, `7.23x` `4-bit` compression, `0.9936` anomaly AUROC).
- **$SO(3)$-equivariant quantization (`lab_feet.equivariant`)**: Quantizes scalar invariant channel-mixing weights `(C_in, C_out)` while rejecting spatial `(2l + 1)` elementwise rounding that would break 3D rotational equivariance $f(X R^\top) = f(X) R^\top$ in [`YLM`](https://github.com/yaniguan/YLM) force heads.

## Real Public Datasets & 3-Seed Benchmark (`benchmarks/results/real_datasets_2026.json`)

`lab_feet.datasets` (`OPEN_EDGE_DATASETS`) registers **10 commercial-safe SPDX-gated public sensor, vibration, gas-drift, Raman, NIR, and FT-IR datasets** with **pinned SHA-256 digests and exact archive byte sizes** (raising `DatasetIntegrityError` on mismatch unless `allow_unverified_sha256=True`). Results below are `mean` (`+- std`) test accuracies over 3 seeds (`0, 1, 2`):

| Dataset (`dataset_id`) | Shape (`N x d`, `C`) | License | Majority Class (Random) | Teacher FP32 (Random) | Same-Trainer CE (Random) | KL+CE FP32 (Random) | `4-bit` WHT+GPTQ `W4A8` (Random) | Batch Split Kind | Batch Split (`KL+CE` / `4b-WHT` / Majority) | `SpectralResNet1D` `39.1k` `4-bit W4A8` |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| [`mnist1d`](https://github.com/greydanus/mnist1d) | `5,000 x 40` (10) | Apache-2.0 | `0.1020` | `0.5891 +- 0.0120` | `0.5587 +- 0.0118` | `0.5484 +- 0.0077` | `0.5464` | — | *(no batches)* | **`0.9352 +- 0.0057`** |
| [`uci_gas_sensor_drift`](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) | `13,910 x 128` (6, 10b) | CC-BY-4.0 | `0.2165` | `0.9929 +- 0.0015` | `0.9929 +- 0.0005` | `0.9927 +- 0.0011` | `0.9920` | chronological | `0.7286` / `0.7224` / `0.1722` | — |
| [`uci_har_inertial`](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | `10,299 x 561` (6) | CC-BY-4.0 | `0.1865` | `0.9690 +- 0.0189` | `0.9689 +- 0.0193` | `0.9685 +- 0.0209` | `0.9671` | — | *(no batches)* | — |
| [`cwru_bearing_vibration`](https://huggingface.co/datasets/odysseywt/CWRU) | `21,786 x 17` (4, 5b) | MIT | `0.3795` | `0.9769 +- 0.0004` | `0.9745 +- 0.0030` | `0.9720 +- 0.0021` | `0.9364` | fault-size severity extrapolation | `0.5000` / `0.6663` / `0.5000` (near majority) | — |
| [`uci_hydraulic_vibration`](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) | `2,205 x 60` (4, 3b) | CC-BY-4.0 | `0.5109` | `0.9921 +- 0.0031` | `0.9910 +- 0.0053` | `0.9922 +- 0.0034` | `0.9873` | cooler-condition regime | `0.5387` / `0.5014` / `0.5082` (near majority) | — |
| [`sers_bacteria_raman_2026`](https://github.com/erkankaratas-eng/sers-gna-bacteria) | `117 x 1,215` (9, 3b) | MIT | `0.1333` | `0.9111 +- 0.0416` | `0.8889 +- 0.0567` | `0.8778 +- 0.0157` | `0.8778` | per-strain acquisition order | `0.3796` / `0.3704` / `0.1111` | `0.7444 +- 0.0685` |
| [`ethanol_nir_spectroscopy`](https://zenodo.org/records/11190985) | `1,004 x 1,751` (4, 2b) | CC-BY-4.0 | `0.2513` | `0.4827 +- 0.0391` | `0.7738 +- 0.0955` | `0.5584 +- 0.0548` | `0.5558` | archive TRAIN/TEST | `0.4873` / `0.4880` / `0.2520` | `0.4116 +- 0.0132` |
| [`olive_oil_ftir`](https://www.timeseriesclassification.com/description.php?Dataset=OliveOil) | `60 x 570` (4, 2b) | CC-BY-4.0 | `0.4000` | `0.9333 +- 0.0000` | `0.8556 +- 0.0416` | `0.8667 +- 0.0544` | `0.8667` | archive TRAIN/TEST | `0.8889` / `0.8889` / `0.4000` | `0.8000 +- 0.1088` |
| [`coffee_ftir`](https://www.timeseriesclassification.com/description.php?Dataset=Coffee) | `56 x 286` (2, 2b) | CC-BY-4.0 | `0.5119` | `0.9405 +- 0.0168` | `0.9405 +- 0.0168` | `0.9762 +- 0.0337` | `0.9762` | archive TRAIN/TEST | `0.9762` / `0.9643` / `0.5357` | `0.7262 +- 0.1606` |
| [`meat_ftir`](https://www.timeseriesclassification.com/description.php?Dataset=Meat) | `120 x 448` (3, 2b) | CC-BY-4.0 | `0.3333` | `0.9667 +- 0.0471` | `0.9556 +- 0.0628` | `0.9667 +- 0.0471` | `0.9722` | archive TRAIN/TEST | `0.9167` / `0.9278` / `0.3333` | `0.8944 +- 0.1057` |

- **Majority-class baselines and batch split kinds (`#46`)**: "Majority" is the accuracy of the best constant predictor on the same test split (`majority_class_baseline`); splits whose teacher is within 2 points of it are flagged in the JSON (`teacher_within_2pts_of_majority`) and marked "near majority" here. Only `uci_gas_sensor_drift` batches are chronological; the other batch splits hold out a fault size, a cooler regime, a per-strain acquisition tertile or the archive's TEST file (`OpenEdgeDataset.batch_split_kind`).
- **`uci_hydraulic_vibration` input (`#46`)**: the pump-vibration channel `VS1` carries no valve information (every model sat at the `0.5109` majority rate). The parser now uses 30 two-second means of pressure `PS1` (100 Hz) and 30 of volume flow `FS1` (10 Hz), still `60` features, which lifts the random-split teacher to `0.9921 +- 0.0031` (per seed `0.9891`, `0.9909`, `0.9964`). Holding out the 3 % cooler regime remains near majority (teacher `0.5228`, balanced accuracy `0.2873`).
- **`cwru_bearing_vibration` severity extrapolation (`#46`)**: the batch split tests only on `0.028` in faults (`467` samples each of classes 1 and 2). Teacher and `KL+CE` predict class 2 for every sample on all 3 seeds (per-class recall `0 / 1`, balanced accuracy `0.5000`), so the `0.5000` is a collapse, not a drift measurement. Per-class recall and confusion matrices are stored per split in the JSON (`scripts/bench_real_datasets.py` regenerates rows).
- **1D Residual Spectral Conv/MLP (`SpectralResNet1D`)**: On translation-structured 40-point `mnist1d` waveforms, moving from a flat MLP (`0.5484`) to `SpectralResNet1D` (`39,146` params, `156.6 KB` fp32 -> `21.7 KB` packed `4-bit` `WHT+GPTQ W4A8`) lifts test accuracy to **`0.9352 +- 0.0057`**.
- **Random vs Chronological Split (`--smoke-distill`, `#36`)**: On 10-batch `uci_gas_sensor_drift` (`seed 0`), random splitting across all 36 months gives `0.9925` (`KL+CE` / `4-bit MSE`), hiding chronological drift; `split_mode="temporal"` (early batches `train`/`val`, later aging batches `test`) exposes the real drift drop to `0.7285` (`KL+CE`) / `0.7219` (`4-bit MSE`).

## Teacher-Quality Distillation Gating (`benchmarks/results/distill_gating.json`, `#43`, `#49`)

`scripts/bench_distill_gating.py` trains six arms with the same student and trainer on random splits of all 10 open datasets (5 seeds for `ethanol_nir_spectroscopy`, 3 elsewhere): same-trainer `CE`, fixed `KL+CE` (`alpha = 0.25`, `T = 4`), `dataset_gate` (`KL+CE` unless the teacher scores below a CE student on an inner gate split carved from train, then `CE`), per-sample KL masking (`sample_mask`, `sample_mask_conf`) and a small `(alpha, T)` grid tuned on the inner split. A missing archive now aborts the run unless `--allow-skip` is passed, and `skipped` stores only the dataset id and exception type. Mean test accuracy (`wall_seconds = 1234.0`, CPU):

| Dataset | Seeds | Majority | Teacher | CE | KL+CE | `dataset_gate` (CE picks) | `sample_mask` | `sample_mask_conf` | `tuned` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mnist1d` | 3 | `0.1020` | `0.5913` | `0.5587` | `0.5555` | `0.5603` (1/3) | `0.5555` | `0.5582` | `0.5609` |
| `uci_gas_sensor_drift` | 3 | `0.2165` | `0.9899` | `0.9905` | `0.9901` | `0.9901` (0/3) | `0.9902` | `0.9904` | `0.9903` |
| `uci_har_inertial` | 3 | `0.1865` | `0.9644` | `0.9655` | `0.9626` | `0.9635` (1/3) | `0.9626` | `0.9653` | `0.9644` |
| `cwru_bearing_vibration` | 3 | `0.3795` | `0.9715` | `0.9696` | `0.9685` | `0.9684` (1/3) | `0.9683` | `0.9684` | `0.9680` |
| `uci_hydraulic_vibration` | 3 | `0.5109` | `0.9921` | `0.9910` | `0.9922` | `0.9946` (2/3) | `0.9922` | `0.9915` | `0.9909` |
| `sers_bacteria_raman_2026` | 3 | `0.1333` | `0.9111` | `0.8889` | `0.8889` | `0.8778` (1/3) | `0.8889` | `0.8778` | `0.9000` |
| `olive_oil_ftir` | 3 | `0.4000` | `0.9333` | `0.8556` | `0.8667` | `0.8667` (0/3) | `0.8667` | `0.8667` | `0.8778` |
| `coffee_ftir` | 3 | `0.5119` | `0.9405` | `0.9405` | `0.9762` | `0.9643` (1/3) | `0.9762` | `0.9762` | `0.9286` |
| `meat_ftir` | 3 | `0.3333` | `0.9667` | `0.9556` | `0.9667` | `0.9667` (0/3) | `0.9667` | `0.9667` | `0.9722` |
| **`ethanol_nir_spectroscopy`** | 5 | `0.2512` | `0.4705` | `0.7862` | `0.5470` | `0.7862` (5/5) | `0.6674` | `0.6666` | `0.6199` |

- **Weak-teacher dataset (`ethanol_nir_spectroscopy`)**: the teacher (`0.4705`) loses to CE (`0.7862`) by about 0.3, and fixed `KL+CE` costs `0.2392`. `dataset_gate` picks CE on all 5 seeds and matches CE exactly. The inner-split comparison alone is not enough here: it scores a proxy teacher refit on the inner split (gate-split accuracy `0.6612`-`0.7438`), while the teacher that actually produces the soft targets underfits its own training data (train accuracy `0.5033`-`0.6279`, sklearn stops it early). Against the CE student's gate accuracy (`0.7160`-`0.7934`) the proxy alone would keep KD on 1 of 5 seeds. The gate now caps the teacher score at the distillation teacher's training accuracy (`dataset_level_kd_gate(..., teacher_train_acc=...)`); the cap fires on all 5 ethanol seeds and on no other dataset (`gate.teacher_bound_by_train_acc`).
- **Other datasets**: `dataset_gate` is within `0.005` of the better of CE and `KL+CE` on 7 of 9 datasets. It misses on `coffee_ftir` (`-0.0119`) and `sers_bacteria_raman_2026` (`-0.0111`), in each case one test sample on one seed (28 and 30 test samples), from the unchanged inner-split comparison.
- **Pooled (32 runs)**: `dataset_gate` vs CE `8 / 17 / 7` (win / tie / loss, mean diff `+0.0034`); `KL+CE` vs CE `12 / 5 / 15` (`-0.0325`), driven by ethanol. Per-sample masking does not rescue ethanol (`sample_mask` `0.6674`). `success_criteria` in the JSON records these checks.

## Wave 8 GPU 3-Seed Receipt (`benchmarks/results/wave8_real10_gpu.json`)

Archived receipt from `scripts/train_real10_gpu.py --device cuda --seeds 0,1,2` (`schema_version = lab-feet-wave8-gpu/v1`, `NVIDIA L40S`, `torch 2.11.0+cu128`, `smoke = false`, `total_wall_time_s = 1675.4063`, `max_peak_vram_mb = 650.65`). Values are test accuracy `mean +- std` (population `std`) over seeds `0, 1, 2`, copied from `datasets_3seed.<dataset_id>`; per-seed values are in each `per_seed` list:

| Dataset (`dataset_id`) | Majority Class (Random) | `MultiScaleSpectralTeacher1D` FP32 (Random) | `EdgeMLP` WHT+GPTQ `W4A8` (Random) | `SpectralStudent1D` WHT+GPTQ `W4A8` (Random) | `EdgeMLP` ONNX `qlinear` Top-1 Agreement (pre-`#48` exporter) | Batch Split (Teacher / `EdgeMLP W4A8` / Majority) |
|---|---:|---:|---:|---:|---:|---:|
| `mnist1d` | `0.1020` | `0.9902 +- 0.0020` | `0.6007 +- 0.0136` | `0.9677 +- 0.0038` | `0.9245 +- 0.0690` | *(no batches)* |
| `uci_gas_sensor_drift` | `0.2165` | `0.9956 +- 0.0011` | `0.9951 +- 0.0005` | `0.9910 +- 0.0009` | `0.9901 +- 0.0107` | `0.7658 +- 0.0199` / `0.7743 +- 0.0065` / `0.1722` |
| `uci_har_inertial` | `0.1865` | `0.9828 +- 0.0106` | `0.9701 +- 0.0115` | `0.9570 +- 0.0205` | `0.9858 +- 0.0076` | *(no batches)* |
| `cwru_bearing_vibration` | `0.3795` | `0.9792 +- 0.0033` | `0.9776 +- 0.0031` | `0.9498 +- 0.0157` | `0.9626 +- 0.0165` | `0.5000 +- 0.0000` / `0.5000 +- 0.0000` / `0.5000` (near majority) |
| `uci_hydraulic_vibration` (VS1 input, stale) | `0.5109` | `0.5054 +- 0.0218` | `0.4982 +- 0.0150` | `0.5085 +- 0.0062` | `0.9294 +- 0.0743` | `0.5082 +- 0.0000` / `0.5059 +- 0.0006` / `0.5082` (near majority) |
| `sers_bacteria_raman_2026` | `0.1333` | `0.9222 +- 0.0157` | `0.9111 +- 0.0416` | `0.8889 +- 0.0685` | `0.9889 +- 0.0157` | `0.4815 +- 0.0729` / `0.4907 +- 0.0131` / `0.1111` |
| `ethanol_nir_spectroscopy` | `0.2513` | `0.7958 +- 0.0494` | `0.7951 +- 0.0423` | `0.7465 +- 0.0683` | `0.9627 +- 0.0473` | `0.7133 +- 0.0198` / `0.7133 +- 0.0152` / `0.2520` |
| `olive_oil_ftir` | `0.4000` | `0.9333 +- 0.0000` | `0.8556 +- 0.0157` | `0.8445 +- 0.0314` | `0.9667 +- 0.0272` | `0.9111 +- 0.0157` / `0.8778 +- 0.0157` / `0.4000` |
| `coffee_ftir` | `0.5119` | `1.0000 +- 0.0000` | `0.9762 +- 0.0337` | `0.7857 +- 0.0583` | `0.9881 +- 0.0168` | `1.0000 +- 0.0000` / `1.0000 +- 0.0000` / `0.5357` |
| `meat_ftir` | `0.3333` | `0.9833 +- 0.0236` | `1.0000 +- 0.0000` | `0.9278 +- 0.0797` | `0.9778 +- 0.0157` | `0.9611 +- 0.0157` / `0.9778 +- 0.0314` / `0.3333` |

- **`mnist1d` headline**: `SpectralStudent1D` (`37,530` params, `21,120 B` packed `4-bit`) WHT+GPTQ `W4A8` reaches `0.9677 +- 0.0038` (per seed `0.971`, `0.9696`, `0.9624`) vs `0.9902 +- 0.0020` for the `661,122`-param FP32 teacher (per seed `0.993`, `0.9888`, `0.9888`).
- **Stale rows and columns (`annotations` in the receipt)**: the `uci_hydraulic_vibration` row was trained on the VS1-only input and is at the majority-class rate in every column; the parser now uses PS1+FS1 (`#46`) and that row has not been rerun on GPU (the CPU table above has the regenerated numbers). The ONNX agreement column was measured with the pre-`#48` exporter (see the ONNX parity section below). Majority-class baselines were backfilled from labels only (`python scripts/train_real10_gpu.py --add-label-baselines benchmarks/results/wave8_real10_gpu.json`).
- **Consistency check**: `tests/test_wave8_gpu_receipt.py` (stdlib `json` only) verifies the receipt keys against the script's payload and that every stored `mean`, `std`, `min`, and `max` agrees with its `per_seed` list within rounding.

## ONNX `qlinear` = `forward_int8` (`benchmarks/results/onnx_qlinear_parity_cpu.json`, `#48`)

The `qlinear` exporter used to derive its own input scales (`max(p99.9 * 1.15, max * 1.02) / 127`) and re-quantize every hidden pre-bias matmul output through `QLinearMatMul` before the bias, so the exported graph and the benchmarked `forward_int8` path were different functions (Wave 8 agreement as low as `0.8243`). For models with static calibrated clips (`calibrated_act_clip_max`), `export_quantized_graph(..., operator_mode="qlinear")` now emits per layer `Clip(+-clip)` -> `QuantizeLinear(clip / 127)` -> `MatMulInteger` -> `Cast` -> `Mul(x_scale * w_scale)` -> `Add(bias)` (-> `Relu`), the same arithmetic as `forward_int8`; ORT logits match it bit for bit on the digits tests (`tests/test_onnx_qlinear_forward_int8.py`, within one output LSB required). Models without static clips keep the calibrated `QLinearMatMul` path. `verify_onnx_qlinear_parity` re-attaches the clips after the `LFT1` round trip (LFT1 stores weights only), and the microduck W8A8 policy now calibrates its clips on the full validation range (OOD action `R^2` `0.9702` for both `forward_int8` and ONNX).

`scripts/check_onnx_qlinear_parity.py` re-checks the Wave 8 `EdgeMLP` path on CPU: same random splits and edge features, `quantize_edge_mlp_wht_gptq` `W4A8`, ORT vs `forward_int8` top-1 agreement, 3 seeds. The students are CPU same-trainer CE students (the GPU KD students are not stored), so only the agreement columns are comparable with the GPU receipt (`wall_seconds = 1767.1`):

| Dataset | CPU `EdgeMLP` `W4A8` Acc | Legacy exporter: ORT agreement (min) | Current exporter: ORT agreement (min) | Current: ONNX Acc | Wave 8 GPU receipt agreement (pre-`#48`, min) |
|---|---:|---:|---:|---:|---:|
| `mnist1d` | `0.6511` | `0.9615` (`0.9208`) | `1.0000` (`1.0000`) | `0.6511` | `0.8270` |
| `uci_gas_sensor_drift` | `0.9922` | `0.9986` (`0.9977`) | `1.0000` (`1.0000`) | `0.9922` | `0.9750` |
| `uci_har_inertial` | `0.9564` | `0.9941` (`0.9938`) | `1.0000` (`1.0000`) | `0.9564` | `0.9803` |
| `cwru_bearing_vibration` | `0.9734` | `0.9901` (`0.9890`) | `1.0000` (`1.0000`) | `0.9734` | `0.9508` |
| `uci_hydraulic_vibration` | `0.9964` | `1.0000` (`1.0000`) | `1.0000` (`1.0000`) | `0.9964` | `0.8243` |
| `sers_bacteria_raman_2026` | `0.9000` | `0.9667` (`0.9333`) | `1.0000` (`1.0000`) | `0.9000` | `0.9667` |
| `ethanol_nir_spectroscopy` | `0.8423` | `0.9555` (`0.8845`) | `1.0000` (`1.0000`) | `0.8423` | `0.8960` |
| `olive_oil_ftir` | `0.9000` | `1.0000` (`1.0000`) | `1.0000` (`1.0000`) | `0.9000` | `0.9333` |
| `coffee_ftir` | `1.0000` | `0.9643` (`0.9286`) | `1.0000` (`1.0000`) | `1.0000` | `0.9643` |
| `meat_ftir` | `0.9833` | `0.9889` (`0.9667`) | `1.0000` (`1.0000`) | `0.9833` | `0.9667` |

- Minimum agreement over all 30 dataset-seed pairs: current exporter `1.0000`, legacy exporter `0.8845`; ONNX accuracy equals `W4A8` accuracy everywhere. The GPU receipt's ONNX column has not been rerun.

## Real 36-Month Gas-Sensor Drift Abstention (`--smoke-drift`, `#36`)

Evaluated on the full `uci_gas_sensor_drift` archive (`9,989,262 B`, SHA-256 `91e8f466f202...`; `13,910` samples, `128` MOX features, `6` classes, trained & calibrated strictly on **Batch 1** and tested across chronological **Batches 2..10**). All score baselines (`MSP` = `1 - max softmax`, Hendrycks & Gimpel 2017; `Energy` = `-logsumexp(logits)`, Liu et al. NeurIPS 2020) are calibrated to match the 5-gate monitor's **`4.49%`** Batch-1 calibration abstain rate, alongside unlabeled Test-Time Batch Normalization + Conformal Risk Control (`TTN+CRC`):

- **Monitor SRAM Table Footprint by Feature Count (`6` classes)**: `(C + 1) * d + 2 * C + 40` bytes = **`220 B` for `24` features**, **`276 B` for `32` features** (`max_monitor_features=32`), and **`948 B` for all `128` features** (exceeds `512 B` MCU SRAM target and emits an explicit runtime `UserWarning`).

| Batch | `n` | Naive `int4` Acc % | Naive Silent Err % | 5-Gate Hold % | 5-Gate Acc % | 5-Gate Silent Err % | MSP Hold % | MSP Acc % | MSP Silent Err % | MSP AURC | Energy Hold % | Energy Acc % | Energy Silent Err % | Energy AURC | `TTN+CRC` Acc % | `TTN+CRC` Silent Err % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `src_id` (B1) | 89 | 94.38 | 5.62 | 2.25 | 96.55 | 3.37 | 1.12 | 95.45 | 4.49 | 0.0052 | 4.49 | 96.47 | 3.37 | 0.0090 | 95.45 | 4.49 |
| `Batch 2` | 1,244 | 87.62 | 12.38 | 2.73 | 88.18 | 11.50 | 1.37 | 88.43 | 11.41 | 0.0615 | 0.00 | 87.62 | 12.38 | 0.0477 | 84.91 | 14.79 |
| `Batch 3` | 1,586 | 83.54 | 16.46 | 3.97 | 83.19 | 16.14 | 0.32 | 83.55 | 16.39 | 0.0669 | 0.13 | 83.65 | 16.33 | 0.0478 | 82.87 | 16.20 |
| `Batch 4` | 161 | 69.57 | 30.43 | 29.19 | 73.68 | 18.63 | 18.63 | 77.86 | 18.01 | 0.1186 | 0.00 | 69.57 | 30.43 | 0.1099 | 80.30 | 16.15 |
| `Batch 5` | 197 | 45.69 | 54.31 | 12.69 | **38.37** | 53.81 | 3.05 | 46.07 | 52.28 | 0.2773 | 0.00 | 45.69 | 54.31 | 0.2679 | **72.88** | **24.37** |
| `Batch 6` | 2,300 | 50.96 | 49.04 | 1.43 | 50.68 | 48.61 | 14.39 | 56.53 | 37.22 | 0.2143 | 7.83 | 55.24 | 41.26 | 0.1875 | **88.08** | **11.61** |
| `Batch 7` | 3,613 | 43.40 | 56.60 | 5.01 | 45.37 | 51.90 | 25.93 | 56.20 | 32.44 | 0.2562 | 1.83 | 44.07 | 54.91 | 0.2464 | **67.78** | **28.70** |
| `Batch 8` | 294 | 24.49 | 75.51 | 12.93 | 27.34 | 63.27 | 53.74 | 44.85 | 25.51 | 0.4949 | 4.76 | 25.71 | 70.75 | 0.4849 | **66.80** | **27.55** |
| `Batch 9` | 470 | 46.81 | 53.19 | 3.62 | 48.34 | 49.79 | 42.98 | 79.10 | 11.91 | 0.2218 | 2.13 | 47.83 | 51.06 | 0.2362 | **66.00** | **28.72** |
| `Batch 10` | 3,600 | 48.78 | 51.22 | 14.61 | 49.35 | 43.25 | 9.31 | 50.47 | 44.92 | 0.3665 | 0.72 | 48.94 | 50.69 | 0.3234 | 46.36 | 46.00 |

- **Empirical takeaway**: Under gradual multi-year MOX chemical baseline shift without rail saturation, the static 5-gate monitor abstains on only `1.43%–29.19%` of samples and does not improve accepted accuracy on `Batch 5` (`38.37%` vs `45.69%` naive) or `Batch 6` (`50.68%` vs `50.96%`). `MSP` cuts silent errors substantially further on `Batches 6–9` (`11.91%–37.22%`), while unlabeled Test-Time Batch Normalization + Conformal Risk Control (`TTN+CRC`) compensates baseline/gain drift across `Batches 4–9` (`66.00%–88.08%` accepted accuracy).

## Causal Streaming TTN on Label-Blocked Gas Drift (`benchmarks/results/streaming_ttn_gas_drift.json`, `#42`, `#47`)

`scripts/replay_streaming_ttn.py` replays drift Batches `2..10` through the same int4 classifier and TTN+CRC threshold as above, but with the causal `StreamingTTN` normalizer instead of whole-batch statistics, in **file order** and **shuffled within each batch**. The raw batch files are blocked by label (`Dataset/batch6.dat` runs: `2x23, 1x264, 2x100, 3x110, 4x29, 5x140, 6x9, 1x250, 2x451, 5x466, 6x458`), which is also how a bench instrument measures. A plain window or EMA sitting inside a 466-sample run of one class reads that class's mean as drift and subtracts it. Two label-shift robust modes use the classifier's prediction on the normalized sample:

- `class_ema`: one int16 EMA of `x - source_class_mean[c_hat]` per predicted class; the drift offset is the average over classes seen (category-balanced, after RoTTA, CVPR 2023).
- `balanced_window`: `k` samples with at most `ceil(k / C)` per predicted class (prediction-balanced reservoir, after NOTE, NeurIPS 2022).

Batch 6 accepted accuracy % (best setting per mode by file order, `freeze_on_safe_hold = False`; SRAM is the fixed-point state):

| Setting | `full_128d` SRAM | `full_128d` File | `full_128d` Shuffled | `mcu_32d` SRAM | `mcu_32d` File | `mcu_32d` Shuffled |
|---|---:|---:|---:|---:|---:|---:|
| No TTN (`no_ttn_crc`) | 0 B | 56.19 | 56.19 | 0 B | 40.07 | 40.07 |
| Full-batch TTN+CRC (non-causal reference) | — | 88.08 | 88.08 | — | 66.39 | 66.39 |
| `window` k=32 | 8,194 B | 55.31 | 87.43 | 2,050 B | 36.54 | 50.87 |
| `ema` rate=0.01 | 514 B | 60.46 | 88.12 | 130 B | 47.05 | 67.84 |
| `class_ema` rate=0.01 | 1,539 B | **89.28** | **91.49** | 387 B | **72.19** | 63.08 |
| `class_ema` rate=0.02 | 1,539 B | **91.44** | **90.55** | 387 B | 63.08 | 63.32 |
| `balanced_window` k=36 | 9,254 B | 83.17 | 87.64 | 2,342 B | 61.37 | 60.04 |

- **What works**: `class_ema` removes the order dependence. In `full_128d` every `class_ema` setting meets the accuracy rule (Batch 6 `>= 69.5` and silent error `<=` naive in all batches) in **both** orders (`settings_meeting_accuracy_rule_in_both_orders_ignoring_sram_budget`), against a best of `60.46` in file order for the plain modes.
- **What does not (yet)**: no setting meets the full rule *within the 512 B SRAM budget*, so `settings_meeting_success_in_both_orders` is still empty for both `full_128d` and `mcu_32d`. Per-class state for 128 features and 6 classes is `1,539 B`. In `mcu_32d` `class_ema` fits (`387 B`) and meets the rule in file order (`72.19`) but reaches only `63.08` shuffled, below the `69.5` bar and below the non-causal full-batch reference (`66.39`). `balanced_window` needs `k >= 36` to help and does not fit either budget. A plain window of `k = 1` is the identity and was removed from the grid; plain EMA state is `514 B` at 128 features. Full-batch TTN+CRC remains the only drift compensation that fits the 128-feature budget.

## Bioprocess Batch Operation & Sensor-Drift Telemetry Pipeline (`src/lab_feet/bioprocess_log_pipeline.py`)

`lab_feet.bioprocess_log_pipeline` provides a zero-`scipy` / zero-`pandas` / zero-`torch` L0 edge telemetry pipeline for industrial fermentation batch logs and multi-year chemical sensor-drift streams:

- **Supported Sources & Fail-Closed SPDX License Gate (`verify_bioprocess_license`)**:
  - **IndPenSim / `indpensim-bench`** (`10.17632/pdnjz7zz5x.1` `CC-BY-4.0`, `10.5281/zenodo.24544536` `Apache-2.0`, `Penicillium` `10.5281/zenodo.24375106` `MIT`): parses CSV and JSON/JSONL fermentation logs via Python stdlib `csv`/`json` + `numpy`, detects batch boundaries from explicit batch IDs or `Time (h)` resets across batches `1–100` (`recipe_driven` `1–30`, `operator_controlled` `31–60`, `raman_apc` `61–90`, `fault_injected` `91–100` / `fault_ref > 0`), and handles zero-Raman instrument warm-up/dropout rows via strictly causal within-batch forward-fill (zero future lookahead).
  - **UCI Gas Sensor Array Drift** (`10.24432/C5RP6W` `CC-BY-4.0`): parses `batch1.dat`..`batch10.dat` SVMLight `128`-dim MOX sensor features across `36` chronological drift months.
  - Rejects `UNASSERTED` and non-commercial (`-NC`) sources fail-closed when `commercial_only=True`.
- **3-Stage Leakage-Free Edge Conditioning & `BPT1` Telemetry Export**:
  1. **Stage 1 — Batch/Regime-Aware Chronological Split**: keeps entire fermentation batches intact (`normal_vs_fault` or `regime_ablation` `R1 -> R2`) with zero within-batch row leakage, and splits UCI Gas Sensor Drift strictly monotonically by chronological month batches (`1–6` train, `7–8` val, `9–10` drift test).
  2. **Stage 2 — Pure-NumPy `SG-SNV` + Setpoint Conditioning (`fit_on_train_only=True`)**: applies polynomial Vandermonde Savitzky-Golay smoothing/derivatives + per-sample `SNV` to online Raman spectra concatenated with online process variables (`Fs`, `Fg`, agitator power, `pH`, `T`, `DO2`, `V`) scaled strictly using training-split `robust_iqr` (`median`/`IQR`) or `zscore` statistics.
  3. **Stage 3 — Edge `int8`/`W4A8` Quantized Packet & IEEE 802.3 `CRC-32`**: packs `int8` telemetry frames, scale factors, training normalizer SHA-256, and optional `W8A8`/`W4A8` `LFT1` soft-sensor weights into `BPT1` binary packets verified fail-closed by IEEE 802.3 `CRC-32`.

```bash
# Verify pinned SHA-256 archives (24544536_indpensim_bench.zip & UCI Gas Drift) into data/bioprocess_logs/manifest.json
python scripts/fetch_bioprocess_logs.py --smoke-pipeline

# Run Stage 1-3 bioprocess telemetry CLI and inspect CRC-32-verified BPT1 packet
python -m lab_feet.bioprocess_log_pipeline --smoke --export-packet reports/bioprocess_w4a8.bpt1
python -m lab_feet.bioprocess_log_pipeline --inspect-packet reports/bioprocess_w4a8.bpt1
```

## Open-source repos

Stars as of 2026-11-18.

| Repo | What | Stars | License |
|---|---|---|---|
| [ollama/ollama](https://github.com/ollama/ollama) | Get up and running with Kimi, GLM, MiniMax, DeepSeek, gpt-oss, Qwen, Gemma and other... | 187,492 | MIT |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | LLM inference in C/C++ | 135,599 | MIT |
| [mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) | Universal LLM Deployment Engine with ML Compilation | 23,402 | Apache-2.0 |
| [artidoro/qlora](https://github.com/artidoro/qlora) | QLoRA: Efficient Finetuning of Quantized LLMs | 11,072 | MIT |
| [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | Accessible large language models via k-bit quantization for PyTorch. | 8,544 | MIT |
| [pytorch/executorch](https://github.com/pytorch/executorch) | On-device AI across mobile, embedded and edge for PyTorch | 5,180 | custom (see repo) |
| [dusty-nv/jetson-containers](https://github.com/dusty-nv/jetson-containers) | Machine Learning Containers for NVIDIA Jetson and JetPack-L4T | 4,902 | custom (see repo) |
| [huggingface/distil-whisper](https://github.com/huggingface/distil-whisper) | Distilled variant of Whisper for speech recognition. 6x faster, 50% smaller, within 1%... | 4,117 | MIT |
| [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq) | [MLSys 2024 Best Paper Award] AWQ: Activation-aware Weight Quantization for LLM... | 3,667 | MIT |
| [huggingface/optimum](https://github.com/huggingface/optimum) | Accelerate inference and training of Transformers, Diffusers, TIMM and Sentence... | 3,524 | Apache-2.0 |
| [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) | Code for the ICLR 2023 paper "GPTQ: Accurate Post-training Quantization of Generative... | 2,403 | Apache-2.0 |
| [mit-han-lab/smoothquant](https://github.com/mit-han-lab/smoothquant) | [ICML 2023] SmoothQuant: Accurate and Efficient Post-Training Quantization for Large... | 1,705 | MIT |
| [ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel) | LLM model quantization (compression) toolkit with HW acceleration support for Nvidia... | 1,293 | custom (see repo) |

## Papers

| Paper | Venue | Link |
|---|---|---|
| Distilling the Knowledge in a Neural Network | NIPS 2014 workshop | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) |
| A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks | ICLR 2017 | [arXiv:1610.02136](https://arxiv.org/abs/1610.02136) |
| Energy-based Out-of-distribution Detection | NeurIPS 2020 | [arXiv:2010.03759](https://arxiv.org/abs/2010.03759) |
| ReAct: Out-of-distribution Detection With Rectified Activations | NeurIPS 2021 | [arXiv:2111.12797](https://arxiv.org/abs/2111.12797) |
| GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | ICLR 2023 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) |
| SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models | ICML 2023 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) |
| Conformal Risk Control | ICLR 2024 | [arXiv:2208.02814](https://arxiv.org/abs/2208.02814) |
| SpinQuant: LLM Quantization with Learned Rotations | ICLR 2025 | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) |
| BitVLA: 1-bit Vision-Language-Action Models for Robotics Manipulation | arXiv 2025 | [arXiv:2506.07530](https://arxiv.org/abs/2506.07530) |

## Conferences and workshops

- [MLSys](https://mlsys.org/)
- [Embedded Vision Summit](https://www.embedded-vision.com/summit)
- [ICML](https://icml.cc/)
- [CoRL - Conference on Robot Learning](https://www.corl.org/)

## Progress

Recent results, newest first. Date = first arXiv version; each line is a short summary of the abstract.

| Date | Paper | In one line |
|---|---|---|
| 2026-10-14 | [Seeing at the Edge: Energy Characterization of Vision-Language Model Inference on Edge Platforms](https://arxiv.org/abs/2610.20136) | Energy of a 2B vision-language model on a Raspberry Pi 5 with NPU and on a small GPU board; NPU offload cuts energy per token by about two thirds. |
| 2026-07-09 | [Rethinking Small VLM Quantization: From Component-Wise Analysis to Hardware-Aware Edge Deployment](https://arxiv.org/abs/2607.08029) | Component-wise quantization of small VLMs on edge boards: MoE backbones tolerate INT4 better than dense ones. |
| 2026-07-02 | [Embodied.cpp: A Portable Inference Runtime of Embodied AI Models on Heterogeneous Robots](https://arxiv.org/abs/2607.02501) | Embodied.cpp: a portable C++ runtime for running robot policy models on mixed edge hardware. |
| 2025-06-09 | [BitVLA: 1-bit Vision-Language-Action Models for Robotics Manipulation](https://arxiv.org/abs/2506.07530) | BitVLA: a vision-language-action model with ternary weights {-1, 0, 1} for manipulation. |

## 15-Repository Auto-Lab Wire Contract (`autolab-wire/v1`, Fail-Closed `#35`)

[`autolab_wire.py`](autolab_wire.py) implements the fail-closed Layer `L0` edge runtime node (`REPO_ID = "lab-feet"`, `LAYER = "L0"`):

- **Fail-closed verification (`process_packet`)**:
  - Short-circuits unchanged when `packet["halted"]` is `True`, and blocks tainted upstream checkpoints (`split_guard_clean is False`) with `L0_FEET_UPSTREAM_SPLITGUARD_BLOCK`.
  - Verifies SHA-256 digests (`checkpoint_sha256` and `calibration_sha256`), halting on mismatch with `L0_FEET_CHECKPOINT_SHA256_MISMATCH`.
  - Halts with **`L0_FEET_CALIBRATION_REQUIRED`** whenever a hot-loaded student checkpoint lacks a non-empty finite 2D calibration split `(calibration_X, calibration_y)` matching its input/output dimensions.
  - Clamps packet `max_acc_drop_permille` to `<= 15` (a packet may tighten the cap, never raise it) and halts with `L0_FEET_QUANT_DRIFT_BLOCK` if `quant_acc_drop_permille > max_acc_drop_permille` or nibble round-tripping fails.
  - Enforces a calibration accuracy floor `min_cal_acc_permille` (default `700`, clamped `>= 700`), halting constant or degenerate students with **`L0_FEET_ACCURACY_FLOOR_BLOCK`**.
  - Builds the unrelaxed calibrated 2-layer `DriftAbstainingInt4Classifier` (`220 B` monitor tables + scratch for `24` features, `6` classes) and halts with **`L0_FEET_MONITOR_UNAVAILABLE`** when the monitor cannot be constructed (`ood_monitor_active = False`, e.g., on 3+ layer students) unless `allow_unmonitored_student = True` is explicitly set and logged in `trace`. Drifted inputs halt with `L0_FEET_SAFE_HOLD_ABSTAIN`.
- **Emitted `edge_runtime` fields & provenance**:
  - Emits `quantization`, `nibble_roundtrip_exact`, `packed_bytes`, `quant_acc_drop_permille`, `max_acc_drop_permille`, `cal_fp32_acc_permille`, `cal_int4_acc_permille`, `min_cal_acc_permille`, `ood_monitor_active`, `allow_unmonitored_student`, `sensor_source` (`"packet"` vs `"derived_from_protocol_hash"`), `interlocks_source` (`"packet_passthrough"`), `monitor_regime`, `fp32_pred_class`, `int8_pred_class`, `int4_pred_class`, `fp32_int4_pred_agree`, `checkpoint_sha256`, `calibration_sha256`, `checkpoint_source`, and `safe_hold_abstained`.
  - **Provenance note**: When `sensor_features` is omitted from the packet, `sensor_source = "derived_from_protocol_hash"` deterministically hashes `protocol_sha256` and `manipulation` fields; these derived vectors and the `interlocks_source = "packet_passthrough"` flags (`dispense_error_permille`, `aspiration_clean`, `incubation_window_clean`, `seal_intact`) are **not physical benchtop measurements**.

Full technical specification: [`docs/ARCHITECTURE_AND_HISTORY.md`](docs/ARCHITECTURE_AND_HISTORY.md).

## Repository Layout

```text
lab-feet/
├── .github/workflows/
│   └── demo.yml                      # Linux (+ onnxruntime) / Windows / macOS CI
├── benchmarks/results/
│   └── real_datasets_2026.json       # Committed 10-seed digits + 10-dataset real benchmarks
├── community_extensions/
│   └── drift_abstaining_int4.py      # Int4/int8 OOD & clipping SAFE_HOLD monitor (220 B @ 24d)
├── demo/
│   ├── distill_quantize.py           # Benchmark runner (--seeds N, threshold gates, LFT1 export)
│   └── output.txt                    # Captured seed-0 + 10-seed + synthetic toy benchmark report
├── docs/
│   └── ARCHITECTURE_AND_HISTORY.md   # Deep technical specification & mathematical invariants
├── lean/
│   └── LabFeetLean.lean              # Lean 4 nibble, saturating requant, SRAM & 5-gate OOD proofs
├── schema/
│   └── benchmark_report.schema.json  # Draft 2020-12 JSON Schema for benchmark JSON reports
├── scripts/
│   ├── fetch_bioprocess_logs.py      # IndPenSim & UCI Gas Drift SHA-256 verifier & manifest builder
│   ├── fetch_open_datasets.py        # SHA-256-verified dataset fetcher, --smoke-distill & --smoke-drift
│   └── train_real10_gpu.py           # Wave 8 3-seed GPU spectral teacher + KD + W4A8 + ONNX qlinear runner
├── src/lab_feet/
│   ├── __init__.py                   # Public package API
│   ├── benchmarks.py                 # Single-seed & N-seed digits + synthetic toy benchmarks
│   ├── bioprocess_log_pipeline.py    # IndPenSim & UCI Gas Drift Stage 1-3 SG-SNV, W4A8 & CRC-32 pipeline
│   ├── cli.py                        # `lab-feet` CLI (benchmark, inspect-binary, export-c/onnx)
│   ├── datasets.py                   # 10-dataset SHA-256 registry, temporal splits & drift baselines
│   ├── distill.py                    # Zero-mean MSE & hybrid T^2 KL + CE / plain CE Adam trainer
│   ├── equivariant.py                # SO(3)-equivariant scalar irrep weight quantization & guards
│   ├── export_c.py                   # Freestanding zero-malloc C99 / CMSIS-NN `.rodata` exporter
│   ├── export_onnx.py                # ONNX opset >= 21 INT4/INT8 QDQ & MatMulInteger qlinear exporter
│   ├── frontier.py                   # WHT+GPTQ W4A8, 39.1k SpectralResNet1D, MSP/Energy/ReAct/TTN+CRC
│   ├── quantize.py                   # Symmetric/asymmetric per-tensor/channel int8/4-bit & W8A8/W4A8
│   ├── runtime.py                    # Cross-platform cpu_model, BLAS pinning, forward & percentiles
│   ├── serialize.py                  # Flat little-endian LFT1 binary serializer & verifier
│   └── spectral_gpu.py               # SavitzkyGolaySNVTransform, MultiScaleSpectralTeacher1D & W4A8 KD
├── tests/
│   ├── test_autolab_wire.py          # Fail-closed autolab-wire/v1 L0 packet & provenance tests (#35)
│   ├── test_bioprocess_log_pipeline.py # IndPenSim/UCI Gas splits, causal Raman, SG-SNV & CRC-32 tests
│   ├── test_community_extensions.py  # Int4 OOD monitor SRAM, logits & Lean 5-gate parity tests
│   ├── test_distill_quantize.py      # Offline pytest suite covering issues #1..#37 & ONNX Runtime
│   ├── test_open_datasets_2026.py    # 10-dataset parsers, SHA-256 gate, temporal split & drift tests
│   └── test_spectral_gpu.py          # Zero-leakage SG-SNV, multi-scale teacher KD & ONNX qlinear tests
├── autolab_wire.py                   # Fail-closed L0 node for the 15-repo autolab-wire/v1 pipeline
├── LICENSE                           # MIT License
├── pyproject.toml                    # Package build metadata (`dev` & `edge` extras)
├── README.md                         # Overview, 10-seed & real-dataset benchmarks, and wire contract
└── requirements.txt                  # Pinned minimum numpy>=1.26 and scikit-learn>=1.4
```

## Contributing

Found a broken link or a missing dataset, repo, or paper? Open an issue or a pull request.

## License

Code in this repo: MIT ([`LICENSE`](LICENSE)). Listed datasets, repos, and papers keep their own licenses.
