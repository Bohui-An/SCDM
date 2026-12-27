# Structure-aware Compression Diffusion Models (SCDM)

**Paper:** [Structure-aware Compression Diffusion Models](https://arxiv.org/abs/2612.32987v1)

This repository provides the official implementation of **Structure-aware Compression Diffusion Models (SCDM)**.

## Repository Status

Currently, we release the implementation and reproduction materials for the physical single linear oscillator (LA) dataset experiments.

Code, datasets, and reproduction scripts for other experiments are currently being organized and will be added progressively.

## Repository Structure

```text
SCDM/
├── README.md
└── Physical_Datasets/
    └── LA/
        ├── SCDM_rla.py
        ├── inter.py
        ├── real_linear_a.txt
        ├── kappa.sh
        ├── lift.sh
        └── u.sh
```

## Current Release: Physical RLA Dataset

The `Physical_Datasets/LA/` directory contains the code and scripts for reproducing the experimental results of SCDM on the RLA dataset.

The RLA dataset contains physical state observations, where the last three columns are used as the variables \(x\), \(a\), and \(v\).

### Files

- `SCDM_rla.py`: Main training and evaluation script.
- `real_linear_a.txt`: RLA dataset.
- `kappa.sh`: Sensitivity experiments for the compression strength \(\kappa\).
- `u.sh`: Sensitivity experiments for the subspace dimension \(u\).
- `lift.sh`: Robustness experiments for the lifting dimension \(D\).
- `inter.py`: Interpretability analysis of the learned structural representations.

## Citation

If you find our work relevant to your research, please cite:

```bibtex
@misc{an2026structureawarecompressiondiffusionmodels,
      title={Structure-aware Compression Diffusion Models},
      author={Bohui An and Sinno Jialin Pan and Zhongqi Lu},
      year={2026},
      eprint={2612.32987},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.32987},
}
```