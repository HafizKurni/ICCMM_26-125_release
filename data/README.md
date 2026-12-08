# Data

The image files are not redistributed in this repository. Everything needed to
interpret the split and to audit the dataset is included.

## What was used

An extended MNIST collection of 89,470 unique 28×28 grayscale images, downloaded
on 8 December 2026 from the Hugging Face mirror:

- Repository: https://huggingface.co/datasets/seftontycho/mnist-extended-1
- Licence stated on the card: MIT
- Size: 27.8 MB, arranged as `training/` (76,185 images) and `testing/`
  (13,285 images)

Composition, verified by checksum against the official MNIST files:

| Component | Images |
|---|---|
| Official MNIST training set | 60,000 (all present) |
| Official MNIST test set | 10,000 (all present) |
| Additional unique images | 19,470 (provenance unverified) |
| Total | 89,470 |

Class counts range from 7,879 (digit 5) to 9,685 (digit 2), so the collection is
imbalanced, unlike the "approximately balanced" description in the earlier
manuscript draft.

Audit result (`audit/audit_report.json`): 1 exact duplicate pair, 191
near-duplicate pairs at a mean absolute pixel difference ≤ 2, 371 images in
duplicate groups (0.41%), 0 label conflicts. No images were removed.

## Relationship to the Kaggle dataset cited in the draft

The manuscript references the Kaggle "MNIST Extended Dataset" by Palashi ITK
(`palashiitk/mnist-extended-dataset`). Kaggle's API reports that artefact as
383.7 MB containing 210,000 images, constructed as 42,000 Digit Recognizer
training images plus four shifted copies of each, published 2020-06-29 under an
unknown licence.

That is not the collection benchmarked here: 210,000 ≠ 89,470, the arrangement
differs (single CSV vs image folders), and a 5× shifted-copy set would show
massive near-duplication rather than the 191 pairs found. The two datasets must
not be conflated in the manuscript. If the Kaggle file is used in future work,
split by source image, otherwise shifted copies of the same digit will appear in
both training and test.

## Rebuilding `data/raw.npz`

`digit_benchmark.py prepare` reads either a directory tree of images or a CSV:

```bash
python code/digit_benchmark.py prepare --source /path/to/mnist-extended-1
python code/digit_benchmark.py audit --mnist-root /path/to/torchvision-data
python code/digit_benchmark.py split --seed 42
```

`prepare` writes `data/raw.npz` (images + labels + origin), `audit` writes
`data/audit_report.json`, and `split` writes `data/splits.npz`, `data/groups.npy`
and `data/split_summary.json`. The split files shipped here were produced by
exactly these commands.

## Split

Group-aware, stratified 80/10/10, seed 42:

| Split | Images |
|---|---|
| Train | 71,580 |
| Validation | 8,944 |
| Test | 8,946 |
| Train subsets | 7,159 / 17,895 / 35,791 / 71,580 |

Group-aware means near-duplicate images cannot straddle the train/test boundary.
