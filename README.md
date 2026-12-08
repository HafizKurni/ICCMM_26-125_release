# ICCMM 26-125 — CNN depth benchmark on extended MNIST

Code, split files, per-run training logs, and test-set predictions for a
controlled benchmark of eight convolutional architectures on an extended MNIST
digit dataset. Every number in the associated manuscript can be recomputed from
the files in this repository without retraining: each run ships its 8,946 × 10
matrix of test probabilities.

Produced 8–9 December 2026.

## What was run

Eight architectures under one preprocessing, augmentation, optimisation and
evaluation protocol:

| Model | Conv layers | Parameters | Role |
|---|---|---|---|
| CNN-A | 2 | 522,442 | 2 × 2 design: shallow, low capacity |
| CNN-B | 4 | 1,849,066 | depth reference |
| CNN-C | 6 | 4,108,362 | 2 × 2 design: deep, high capacity |
| CNN-A-wide | 2 | 4,105,052 | shallow, high capacity (6.586× width) |
| CNN-C-slim | 6 | 528,885 | deep, low capacity (0.162× width) |
| LeNet-5 | 2 | 61,706 | classical baseline |
| ResNet-18 (28×28) | 20 | 11,172,810 | residual baseline |
| MobileNetV2 (0.5) | 52 | 700,202 | efficient baseline |

40 main runs (8 models × 5 seeds, 0–4) and 36 training-size runs
(4 models × 3 subset sizes × 3 seeds). Protocol: AdamW, lr 1e-3, weight decay
1e-4, batch 128, ≤50 epochs, ReduceLROnPlateau (factor 0.5, patience 3), early
stopping patience 8 on validation loss, augmentation ±10° rotation / ±10%
translation / 0.90–1.10 scale, dropout 0.25 (conv) and 0.5 (FC).

## Headline results

Mean ± SD over converged seeds, 8,946 held-out test images:

| Model | Accuracy (%) | Error (%) |
|---|---|---|
| ResNet-18 (28×28) | 99.46 ± 0.03 | 0.54 |
| CNN-C | 99.45 ± 0.05 | 0.55 |
| CNN-B | 99.44 ± 0.05 | 0.56 |
| MobileNetV2 (0.5) | 99.43 ± 0.05 | 0.57 |
| CNN-C-slim | 99.36 ± 0.05 | 0.64 |
| LeNet-5 | 99.28 ± 0.06 | 0.72 |
| CNN-A | 99.23 ± 0.05 | 0.77 |
| CNN-A-wide | 98.82 ± 0.29 | 1.18 |

Depth 2 → 6 conv: +0.217 pp (Holm-adjusted p = 0.012). Depth 4 → 6: +0.007 pp
(p = 0.82). Depth at matched 4.11M parameters: +0.648 pp. Two-way ANOVA partial
η²: depth 0.685, capacity 0.266, interaction 0.510.

One run failed to converge: CNN-A-wide, seed 1, 30.08% test accuracy. The rule
applied throughout is test accuracy < 90% = failed convergence. That run is
excluded from the headline table and reported separately in `results/`.

## Layout

```
code/                 benchmark, analysis, plotting and queue-worker scripts
splits/               group-aware 80/10/10 split + group ids (seed 42)
audit/                duplicate / label-conflict / MNIST-overlap report
runs/<model>_s<seed>_f<frac>/
                      config.json, history.csv, test_probs.npz
results/              tables, figures, paper_numbers.json
logs/                 worker logs (start/finish, return code per job)
```

`config.json` records the model, seed, training fraction, n_train/val/test,
parameter count, hyperparameters, best epoch, epochs run, training seconds and
GPU. `history.csv` has per-epoch train/val loss and accuracy, learning rate and
epoch time. `test_probs.npz` holds `y` (labels) and `probs` (8,946 × 10 softmax
outputs). Model weights are not included; predictions are sufficient to rebuild
every table.

## Reproducing

```bash
pip install -r requirements.txt

# recompute every table and figure from the shipped predictions (run at repo root)
python code/paper_analysis.py

# regenerate the confusion matrix and ROC curves for one run
python code/make_class_figures.py --run runs/cnn_c_s3_f100 --out results/paper --label CNN-C

# retrain a single configuration from scratch (needs the images, see data/README.md)
python code/digit_benchmark.py train --model cnn_c --seed 0 --frac 1.0
```

`paper_analysis.py` reads `runs/`, `results/xdata_per_run.csv` and
`results/table4_efficiency.csv` relative to the working directory, so run it
from the repository root.

## Data

The images themselves are not redistributed here. The benchmark used an
extended MNIST collection of 89,470 unique 28×28 grayscale images obtained from
the Hugging Face mirror `seftontycho/mnist-extended-1` (MIT licence) on
8 December 2026. All 60,000 official MNIST training images and all 10,000
official MNIST test images are present in that collection; the remaining 19,470
images are additions whose provenance could not be verified. `audit/` records
the full findings: one exact duplicate pair, 191 near-duplicate pairs (371
images, 0.41%), no label conflicts.

Note for readers comparing against the published Kaggle "MNIST Extended
Dataset" (Palashi ITK): that artefact is 210,000 images built as 42,000 Digit
Recognizer images plus four shifted copies each, and it is *not* the collection
benchmarked here. See `data/README.md`.

## Compute

20 runs on an NVIDIA RTX 3060 (12 GB) and 56 on an RTX 4070 Ti SUPER (16 GB),
identical hyperparameters, PyTorch 2.11.0 + CUDA 12.8. All efficiency figures
(MMACs, CPU latency at batch 1, GPU throughput at batch 256, seconds per epoch)
come from a single-device benchmark on the 4070 Ti SUPER, so they are
internally comparable; wall-clock training times across the two devices are not.

## Citation

See `CITATION.cff`. Code is MIT licensed; tables and figures are CC BY 4.0.
The underlying images remain subject to their source licence.
