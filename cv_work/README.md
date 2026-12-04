# Computer Vision and Multimodal Evaluation

This module extends Mozar with pretrained image forensic
detectors and multimodal image manipulation detection.

## Contributions

- Integration of pretrained TruFor and FLAME detectors.
- Reproducible PyTorch GPU inference using CUDA and Slurm.
- FLAME checkpoint architecture and preprocessing fixes.
- Checkpoint integrity verification using SHA-256.
- Resumable inference with incremental prediction storage.
- Pixel-level manipulation localization.
- Detector-score calibration and logistic-regression late fusion.
- Grouped cross-validation and paired bootstrap evaluation.

## Experimental Results

The evaluation dataset contains 1,986 Reddit posts,
including 99 confirmed manipulated posts and 1,976
unique images.

| Model | AUROC | AP |
|---|---:|---:|
| Raw TruFor | 0.6960 | 0.1915 |
| Raw FLAME | 0.5022 | 0.0486 |
| Calibrated TruFor | 0.6900 | 0.1450 |
| Calibrated FLAME | 0.4626 | 0.0454 |
| Account history | 0.6119 | 0.0702 |
| TruFor + history | 0.7152 | 0.1390 |
| FLAME + history | 0.6167 | 0.0718 |
| Visual ensemble | 0.6896 | 0.1419 |
| Full fusion | 0.7153 | 0.1373 |

Adding account history to calibrated TruFor improved
AUROC by 0.0252, with a 95% paired bootstrap confidence
interval of [0.0062, 0.0444].

An improvement in average precision was not established.

## GPU Inference

FLAME successfully processed 1,976 unique images on an
NVIDIA H100 NVL GPU with zero inference failures during
the successful full-dataset run.

Mean per-image processing latency: 0.264 seconds.

## Main Files

- trufor_maps.py: TruFor inference and localization.
- flame_detect.py: Resumable FLAME inference.
- cv_eval.py: Calibration, fusion and statistical evaluation.
- visualize.py: Qualitative localization visualizations.
- mozar_finalize.py: Additional evaluation and verification.
- flame_inference_fix.patch: FLAME compatibility fixes.
- flame_version.txt: Upstream FLAME commit identifier.
- flame_checkpoints.sha256: Checkpoint fingerprints.
- flame_requirements_locked.txt: Environment dependencies.

## Reproducibility

The pretrained detector weights were not modified or
fine-tuned. FLAME inference initialization and preprocessing
were adapted to match the released model configuration.

Model checkpoints, raw Reddit images, individual predictions,
Python environments and external repositories are not
included in this module.

The inference scripts were developed for the SJSU HPC
environment and may require path and environment adjustments
on other systems.

## Limitations

Localization results are qualitative because pixel-level
ground-truth masks are unavailable.

FLAME results describe performance under our implemented
inference procedure rather than a complete independent
reproduction of its original benchmark evaluation.

## Contributor

Lazar Cankovic
