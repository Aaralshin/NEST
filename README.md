# NEST

Official code package for **NEST: Tackling Dataset-Level Distribution Shifts via Regime-Oriented Mixture-of-Experts**.

NEST targets long-term forecasting on heterogeneous time series whose samples are governed by different latent operational regimes. It represents temporal slices in a moment-entropy space, discovers latent regimes, trains regime-specialized experts, and uses a regime-oriented router to aggregate expert predictions for each input window.

<p align="center">
  <img src="assets/nest_regime_shift.png" alt="Dataset-level distribution shift in network traffic" width="72%">
</p>

## Highlights

- **Dataset-level distribution shifts:** Models global structural shifts caused by changing operational regimes.
- **Moment-entropy regime discovery:** Partitions temporal slices with statistics and structural complexity features, including mean, variance, and SVD entropy.
- **Two-phase dense MoE:** First trains regime-specialized experts, then freezes them and trains a router for adaptive prediction aggregation.
- **Regime-oriented routing:** Combines temporal content scores with distance-aware modulation to discovered regime centroids.
- **Interpretable expert specialization:** Expert attention patterns and permutation analysis reveal structured alignment between discovered regimes and expert behavior.

## Forecasting Framework

This repository includes NEST and a unified long-term forecasting framework for running time-series experiments. The framework supports both command-line configuration and YAML-based configuration through `-c/--config`, and provides shared data loading, preprocessing, training, evaluation, and logging utilities.

The current release keeps the implementation focused on NEST. The framework interface is designed to support future integration of additional forecasting models and controlled comparisons under the same data pipeline and experimental settings.

## Method Overview

NEST follows a two-phase pipeline.

<p align="center">
  <img src="assets/nest_framework.png" alt="NEST framework overview" width="95%">
</p>

1. **Regime discovery and expert specialization.** Training slices are represented in a moment-entropy feature space and clustered into latent regimes. Each regime expert is trained on its assigned subset, while a shared expert captures global patterns.
2. **Router training.** Expert parameters are frozen. The router computes content-based expert weights and refines them using geometric proximity to regime centroids. The final prediction is a dense weighted combination of all expert outputs.

For a training slice, NEST uses both the look-back window and the prediction window to discover regimes during training. At inference time, only the look-back window is used for routing, so future values are not leaked into prediction.

## Results Snapshot

The paper reports state-of-the-art or highly competitive performance across heterogeneous network traffic, Weather, ETT, and physical forecasting benchmarks.

## Repository Layout

```text
.
+-- Code/
|   +-- train.py
|   +-- config.py
|   +-- nest/
+-- Data/
|   +-- dataset/
|       +-- weather.csv
|       +-- ETTh1.csv
|       +-- ETTh2.csv
|       +-- CESNET1.csv
|       +-- CESNET2.csv
|       +-- CESNET3.csv
|       +-- CESNET4.csv
|       +-- CESNET5.csv
+-- assets/
|   +-- nest_regime_shift.png
|   +-- nest_framework.png
+-- requirements.txt
+-- LICENSE
+-- README.md
```

## Code Guide

The main training entry is `Code/train.py`, and the configuration interface is defined in `Code/config.py`. Model selection is handled by `Code/nest/model_factory.py`, where `--model NEST` is registered for experiments.

The NEST implementation is organized around `Code/nest/backbone/models/TSF_MoE.py` and the supporting modules in `Code/nest/backbone/layers/TSF_MoE/`. The two-phase training and evaluation workflow is implemented in `Code/nest/exps/exp_TSF_MoE.py`. Dataset metadata and file mappings are maintained in `Code/nest/data_provider/data_config.py`.

## Environment

Create a fresh Python environment and install the dependencies:

```bash
conda create -n nest python=3.10
conda activate nest
pip install -r requirements.txt
```

If the default PyTorch package does not match your CUDA version, install PyTorch from the official PyTorch instructions first, then install the remaining packages from `requirements.txt`.

## Quick Start

Run commands from the `Code` directory. The default data root is `../Data/dataset/`.

```bash
cd Code
python train.py \
  --model NEST \
  --data ETTh1 \
  --features M \
  --seq_len 512 \
  --label_len 48 \
  --pred_len 96 \
  --train_epochs 1 \
  --batch_size 32
```

The `--data` argument is mapped through `Code/nest/data_provider/data_config.py`, so `--data ETTh1` automatically selects `ETTh1.csv` and the correct variable dimensions.

For a lightweight CPU smoke test, add `--use_gpu False --data_splitNum 2 --freq_factors 1.0 --freq_d_model 8 --freq_d_ff 16 --freq_n_heads 1 --d_model 8 --d_ff 16 --n_heads 1 --e_layers 1 --patch_len 16 --stride 16`.

## Bundled Datasets

This release includes example datasets used by the current code configuration:

`CESNET1` to `CESNET5` correspond to the main CESNET benchmarks reported in the paper.

| Dataset key | CSV file | Target | Variables |
| --- | --- | --- | --- |
| `weather` | `weather.csv` | `OT` | 21 |
| `ETTh1` | `ETTh1.csv` | `OT` | 7 |
| `ETTh2` | `ETTh2.csv` | `OT` | 7 |
| `CESNET1` | `CESNET1.csv` | `n_flows` | 5 |
| `CESNET2` | `CESNET2.csv` | `n_flows` | 5 |
| `CESNET3` | `CESNET3.csv` | `n_flows` | 5 |
| `CESNET4` | `CESNET4.csv` | `n_flows` | 5 |
| `CESNET5` | `CESNET5.csv` | `n_flows` | 5 |

The bundled CESNET files are derived from CESNET-TimeSeries24, which is distributed under CC BY 4.0. Please cite the original dataset when using these files:
Koumar, J., Hynek, K., Čejka, T. et al. CESNET-TimeSeries24: Time Series Dataset for Network Traffic Anomaly Detection and Forecasting. Scientific Data 12, 338 (2025). https://doi.org/10.1038/s41597-025-04603-x

## Example Commands

Weather forecasting:

```bash
cd Code
python train.py --model NEST --data weather --features M --seq_len 512 --label_len 48 --pred_len 96
```

ETT forecasting:

```bash
cd Code
python train.py --model NEST --data ETTh1 --features M --seq_len 512 --label_len 48 --pred_len 192
python train.py --model NEST --data ETTh2 --features M --seq_len 512 --label_len 48 --pred_len 336
```

Network traffic subset forecasting:

```bash
cd Code
python train.py --model NEST --data CESNET3 --features M --seq_len 512 --label_len 48 --pred_len 96
```

Common prediction lengths in the paper are `96`, `192`, `336`, and `720`.

The number of discovered regimes can be controlled with `--data_splitNum`. The release defaults to `4` for a lighter first run; larger values such as `8` can be used for fuller experiments.

## Outputs

Training and evaluation artifacts are written to local runtime directories such as:

```text
Code/checkpoints/
Code/results/
Code/test_results/
```

These generated files are not required for source release and can be excluded from version control.

## Acknowledgements

This project benefits from the open-source time-series forecasting ecosystem and the broader literature on long-term time-series forecasting. We thank the authors and maintainers whose public work has supported reproducible research in this area.

## Citation

NEST has been accepted by IJCAI-ECAI 2026. Before the official proceedings entry is released, please cite the arXiv version:

```bibtex
@article{li2026nest,
  title         = {NEST: Tackling Dataset-Level Distribution Shifts via Regime-Oriented Mixture-of-Experts},
  author        = {Li, Lanhao and Xie, Bingshu and Sun, Lijun and Xue, Xin and Zhou, Haoyi and Li, Jianxin},
  journal       = {arXiv preprint arXiv:2607.06607},
  year          = {2026}
}
```

## License

The NEST code is licensed under the MIT License. Bundled third-party datasets retain their original licenses.
