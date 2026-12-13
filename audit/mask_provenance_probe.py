#!/usr/bin/env python3
"""Runtime probe for mask provenance in the audited training pipeline.

Builds the configured training dataset, draws N forged samples after augmentation,
and compares the mask that reaches the loss with the original annotation.
Writes a JSON summary. Requires the audit environment (mmengine/mmseg + config).

Example:
  python audit/mask_provenance_probe.py --config configs/mix.py --n 200 \
      --out results/mask_provenance_probe.json
"""
import argparse, json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="MMSeg config used for the audited run")
    ap.add_argument("--n", type=int, default=200, help="number of forged samples to inspect")
    ap.add_argument("--out", default="mask_provenance_probe.json")
    args = ap.parse_args()

    from mmengine.config import Config
    from mmseg.registry import DATASETS
    from mmseg.utils import register_all_modules
    import cv2

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(args.config)
    ds = DATASETS.build(cfg.train_dataloader["dataset"])
    data_root = Path(cfg.train_dataloader["dataset"].get("data_root", "."))
    inst_root = Path(cfg.train_dataloader["dataset"]["data_prefix"]["seg_map_path"])
    if not inst_root.is_absolute():
        inst_root = data_root / inst_root

    def sample_of(d):
        return d.get("data_sample") if "data_sample" in d else d.get("data_samples")

    def gt_of(d):
        s = sample_of(d)
        gt = getattr(s, "gt_sem_seg", None) if s is not None else None
        if gt is None or getattr(gt, "data", None) is None:
            return None
        return gt.data.squeeze().cpu().numpy()

    gt_ratios, orig_ratios, retained = [], [], []
    checked = 0
    for i in range(len(ds)):
        if checked >= args.n:
            break
        d = ds[i]
        s = sample_of(d)
        meta = getattr(s, "metainfo", {}) if s is not None else {}
        img = str(meta.get("img_path", ""))
        if "authentic" in img.lower():
            continue
        gt = gt_of(d)
        if gt is None:
            continue
        stem = Path(img).stem
        op = inst_root / (stem + ".png")
        if not op.exists():
            op = inst_root / (stem.split("#")[0] + ".png")
        if not op.exists():
            continue
        om = cv2.imread(str(op), cv2.IMREAD_UNCHANGED)
        if om is None:
            continue
        om = (om > 0).astype(np.uint8)
        if om.shape != gt.shape:
            om = cv2.resize(om, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        om = om > 0
        gt_ratios.append(float((gt > 0).mean()))
        orig_ratios.append(float(om.mean()))
        pos = int(om.sum())
        if pos > 0:
            retained.append(float((om & (gt > 0)).sum() / pos))
        checked += 1

    r = np.asarray(retained, dtype=float)
    summary = {
        "checked_forged_samples": checked,
        "original_positive_ratio": {"mean": float(np.mean(orig_ratios)),
                                     "median": float(np.median(orig_ratios))},
        "augmented_positive_ratio": {"mean": float(np.mean(gt_ratios)),
                                      "median": float(np.median(gt_ratios))},
        "retained_fraction": {"mean": float(r.mean()) if len(r) else None,
                               "median": float(np.median(r)) if len(r) else None,
                               "lt_0.01": int((r < 0.01).sum()) if len(r) else 0,
                               "lt_0.10": int((r < 0.10).sum()) if len(r) else 0},
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
