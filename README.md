# Implementation audit of a two-stage scientific forgery detector

This repository contains the audit protocol, the unit tests, the split files and
the evaluation script for the paper

> **Auditing silent implementation failures in scientific machine learning: a
> reproducibility framework and case study in image forgery detection**

The audited pipeline is described in an unpublished manuscript released together
with its training code; this repository does **not** redistribute that code. It
contains everything needed to (i) verify the three reported defects and (ii)
re-measure the numbers reported in the paper.

---

## 1. What can be reproduced, and how long it takes

| Step | Script | Time | Output |
| --- | --- | --- | --- |
| Audit of the Dice term | `audit/unit_test.py` | < 1 min (CPU) | Table 1 of the paper |
| Split reconstruction | `audit/make_splits.py` | < 1 min | `splits/train.txt`, `splits/val.txt` |
| Factorial ablation, 1,000 iterations | `tools/train.py` + `configs/` | ~4 h on one T4 | 20 checkpoints; Table 3 |
| Full validation | `audit/eval_full.py` | ~10 min | Table 3 and Fig. 1 |
| Full-budget factorial, 3,000 iterations | `tools/train.py` + `configs/` | 12 runs at 3,000 iterations (6 budget runs for E1/E4 + 6 full-budget runs for E2/E3) | Table 4; Supplementary Tables S8 and S19 |
| Stratified analysis | `analysis/stratified.py` | < 1 min (CPU) | Supplementary Table S15 |
| Operating points (evaluation-only) | `audit/sweep.py`, `audit/sweep_per_image.py` | ~15 min + < 1 min | Fig. 3; Supplementary Table S17 |
| Mask-provenance probe | `audit/mask_provenance_probe.py` | a few minutes | Supplementary Table S18 |

The unit test is the part that matters for the audit claim: it runs on CPU and
does not need the dataset, a GPU, or any training.

## 2. Environment

Python 3.10, PyTorch 2.0.1 (CUDA 11.8), MMCV 2.0.1, MMEngine 0.8.3,
MMPretrain 1.0.0, mmsegmentation (the fork that accompanies the audited work).

```bash
pip install -r requirements.txt
python audit/unit_test.py                 # expect the paper's Table 1 values
python audit/make_splits.py --root <DATA_ROOT> --out splits/
```

Set `DATA_ROOT` to the directory containing `train_images/{forged,authentic}`
and `train_masks/`. The dataset is the Recod.ai *Scientific Image Forgery
Detection* Kaggle competition data; see `data/README.md`.

## 3. Dataset layout expected by the scripts

```
<DATA_ROOT>/
├── train_images/forged/<id>.png
├── train_images/authentic/<id>.png            # same <id> as its forged counterpart
└── train_masks/<id>.npy                       # (C,H,W) uint8, C = instances
```

## 4. Reproducing the ablation

The audited code ships a single training configuration for the mixed setting.
`configs/make_configs.py` derives the twenty configurations of the factorial
design from it:

```bash
python configs/make_configs.py \
    --base <AUDITED_REPO>/configs/mix.py \
    --out configs/generated \
    --iters 1000

for cfg in configs/generated/fv_E*_*.py; do
    python <AUDITED_REPO>/tools/train.py "$cfg"
done
```

Each cell differs only in two keys: the Dice entry of the decode head
(`DiceLoss` with `use_sigmoid=True` versus `BinaryDiceLoss`) and the real-mask
mixing probability of the tampering augmentation (`p_real=0.0` versus `0.5`).
The audited augmentation classes do not accept `p_real` as shipped; before training,
apply the runtime patch used for all experiments:

```bash
python audit/patch_p_real.py --code <AUDITED_REPO>
```

With `p_real=0.5`, half of the samples keep the released binary annotation and half
receive the augmentation-rebuilt mask; `p_real=0.0` (E1, E2) never keeps the original mask.
Seeds are 42, 2024, 7, 1 and 2. All other settings are inherited from the base file.

`audit/binary_dice_loss.py` contains the corrected loss used for the "active"
cells; it is registered as `BinaryDiceLoss` and must be importable by the
training code, e.g. by adding `audit/` to `PYTHONPATH`.

## 5. Reproducing the evaluation

```bash
python audit/eval_full.py \
    --root <DATA_ROOT> \
    --splits splits/ \
    --configs configs/generated/ \
    --work-dir runs/ \
    --threshold 0.3
```

The script evaluates all twenty runs on the **full** validation split
(550 forged and 475 authentic images, letterbox preprocessing to 518×518,
batched inference) and prints:

- per-image pixel F1, precision and recall on the forged images;
- pixel-level and image-level false-positive rates on the authentic images;
- pixel F1 stratified by the fraction of positive pixels in the ground truth
  (tiny < 0.5 %, small 0.5–2 %, large > 2 %);
- per-seed values and the five-seed factorial effect estimates.

`audit/sweep_per_image.py` recomputes the operating points of Fig. 3 and
Supplementary Table S17 from the released threshold curves
(`results/data/sweep_5seed.json`, recorded on the E1/E4 budget runs'
1,000-iteration checkpoints): for each cell it selects the threshold with the
highest **per-image** pixel F1 among those whose image-level false-alarm rate is
at or below 5% and 10%. It runs on CPU and writes
`results/sweep_operating_points.json`.

`audit/mask_provenance_probe.py` reproduces the supervision measurement of
Supplementary Table S18: it builds the configured training dataset, draws 200
forged samples after augmentation, and compares the mask that reaches the loss
with the original annotation:

```bash
python audit/mask_provenance_probe.py --config <AUDITED_REPO>/configs/mix.py \
    --n 200 --out results/data/mask_provenance_probe.json
```

It needs the mmseg environment and the competition data (no GPU required).

## 6. Expected numbers

Cell means (five seeds, full validation split, 20 runs). The ± value is the
sample standard deviation over the five seeds (ddof = 1):

| Cell | Dice term | Supervision | Pixel F1 | FP (authentic) |
| --- | --- | --- | --- | --- |
| E1 | inactive | synthetic | 0.155 ± 0.032 | 4.3% |
| E2 | active | synthetic | 0.379 ± 0.025 | 20.9% |
| E3 | inactive | mixed | 0.214 ± 0.036 | 16.6% |
| E4 | active | mixed | 0.469 ± 0.009 | 64.5% |

Effect estimates: Δ_D = +0.239, Δ_M = +0.075, Δ_DM = +0.032.

The per-seed values behind these means are released in
`results/data/main_5seed.json` (the de-overlapped design is in
`results/data/deleak_5seed.json`). The stratified analysis in the paper uses an
independent five-seed replication whose per-image F1 and stratum are released as
`results/data/strata_main.json` and `results/data/strata_e4.json`; its per-seed
values are in Supplementary Table S7.

Threshold behaviour of the two extreme cells (Supplementary Table S17, per-image
pixel F1 curve from `results/data/sweep_5seed.json`):

| Cell | F1 at τ=0.3 | FAR at τ=0.3 | best F1 at FAR ≤ 5% | best F1 at FAR ≤ 10% |
| --- | --- | --- | --- | --- |
| E1 | 0.134 | 3.2% | 0.145 (τ=0.25) | 0.188 (τ=0.10) |
| E4 | 0.471 | 59.7% | 0.145 (τ=0.98) | 0.218 (τ=0.95) |

The corrected configuration therefore has the higher pixel F1 at the fixed
threshold, but at a matched false-alarm budget the two configurations are close:
they are effectively tied under a 5% budget, and the corrected configuration is
only slightly ahead under 10%. What remains of its fixed-threshold advantage is
a large increase in false alarms.

Small deviations are expected across GPU models and library versions; the seed
spread we observe (up to ±0.036 within a cell) is larger than typical hardware
noise.

The full-budget factorial (Table 4; 3,000 iterations; three seeds 42, 2024 and 7;
per-seed values in `results/data/budget_5seed.json` and
`results/data/budget_E2E3.json`) reverses the ranking of the Dice correction:
E1 0.227 ± 0.016 (FAR 1.4%), E2 0.255 ± 0.011 (2.3%), E3 0.320 ± 0.041 (6.7%)
and E4 0.395 ± 0.004 (7.2%), with Δ_D = +0.052, Δ_M = +0.116 and
Δ_DM = +0.048. The operating-point analysis remains evaluation-only on the
1,000-iteration checkpoints; the 3,000-iteration checkpoints were not swept.

The mask-provenance probe (Supplementary Table S18) measures the supervision
that reaches the loss on 200 sampled forged training images: the augmented mask
retains a median of 15.0% (mean 28.2%) of the original annotation's positive
pixels, and 56 of the 200 images retain less than 1%; the mean positive-pixel
ratio is 5.28% in the original annotations and 5.14% in the augmented masks.

## 6b. Systematic scan of the release

`audit/scan_configs.py` applies Step 1 of the audit protocol mechanically: it
parses every `dict(type=..., ...)` loss entry in a release and compares the
configured keys with the `__init__` signature of the registered class. A key that
is absent from the signature but absorbed by a catch-all argument is reported as
unread. Nothing is imported or executed.

```bash
python audit/scan_configs.py <AUDITED_REPO>
```

Result on the audited release (`audit/scan_results.json`): 223 loss entries, of
which 29 are in the 20 author-written configurations and 194 in the vendored
upstream configurations. Four unread keys are reported, all in the author-written
files: `use_sigmoid=False` passed to `DiceLoss` for three-class heads, where the
class default coincides with the intended behaviour. The submission configuration
passes the same key with `use_sigmoid=True` to a single-channel head, which is the
fatal case analysed in the paper: five of the 30 author-written loss entries carry
the unread key.

## 7. Scope and caveats

- Only the segmentation stage is re-trained and re-measured. The instance-pair
  verification stage is audited from the code but not retrained.
- The operating threshold of the main design is fixed a priori at τ = 0.3.
  The exploratory operating-point analysis selects a threshold on the same
  validation split that is used for reporting, so its entries are an upper
  bound rather than a held-out estimate.
- The audited work's private test split is not released; the split used here is
  a random 80/20 split over identifiers, regenerated deterministically by
  `audit/make_splits.py` with seed 42.
- The split audit finds 36 validation identifiers (36/550, 6.5%) with a verified
  near-duplicate in the training half; the de-overlapped design removes the
  corresponding 36 of 2,201 training identifiers (1.6%).
- Scores are therefore not directly comparable with the values reported in the
  audited work; the paper compares orderings and effect magnitudes only.

## 8. Files

```
audit/unit_test.py        five checks on the Dice term (Table 1)
audit/binary_dice_loss.py corrected binary Dice loss
audit/make_splits.py      deterministic split reconstruction
audit/eval_full.py        full-validation evaluation
audit/sweep.py            threshold sweep, false-alarm budget, bootstrap intervals
audit/sweep_per_image.py  operating points from the released per-image F1/FAR curves
audit/mask_provenance_probe.py  mask-provenance probe (Supplementary Table S18)
audit/scan_configs.py     Step-1 scan of every loss entry against its constructor
audit/near_duplicate_audit.py  dHash + correlation audit of the split
audit/de_overlap.py       build the de-overlapped training list
analysis/stratified.py    stratified F1 from the independent replication (Supplementary Table S15)
data/exclusions_train_ids.txt train ids removed in the de-overlapped design
data/affected_val_ids.txt validation ids with a verified near-duplicate
data/near_duplicate_pairs.csv verified cross-split pairs
audit/scan_results.json   output of that scan on the audited release
audit/protocol.md         the five-step audit protocol
configs/make_configs.py   derive the twenty ablation configs
configs/README.md         what differs between the twenty runs
splits/                   train.txt / val.txt identifier lists
data/README.md            dataset download and layout
results/manifest.json     table/figure-to-data map
results/data/             released per-image predictions, budget and sweep curves, strata
results/data/budget_E2E3.json  full-budget E2/E3 per-seed results (Table 4 / Supplementary S8)
results/data/mask_provenance_probe.json  mask-provenance probe summary (Supplementary S18)
results/sweep_operating_points.json  recomputed per-image operating points
```

## 9. Citation

```bibtex
@unpublished{huo2026audit,
  author = {Huo, Zhaodong and Yang, Tianming},
  title  = {Auditing silent implementation failures in scientific machine
            learning: a reproducibility framework and case study in image
            forgery detection},
  note   = {Manuscript submitted to Scientific Reports},
  year   = {2026}
}
```

## 10. License

Code and text in this repository are released under the MIT License; see
`LICENSE`. The dataset is governed by the terms of the Kaggle competition and is
not redistributed here.

