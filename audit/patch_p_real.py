#!/usr/bin/env python3
"""Apply the runtime patch that adds p_real (real-mask mixing) to the
audited augmentation classes.

The audited release's InstanceTamperedAugMix has no p_real argument.  All E3/E4
runs (p_real=0.5) used this patch, applied to a copy of the audited code before
training; E1/E2 (p_real=0.0) are unaffected.  This file reproduces the patch used
in the released experiments (it is the same transformation that was applied in
the Kaggle notebooks).

Usage:
  python audit/patch_p_real.py --code /path/to/mmsegcode
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="path to the audited mmsegcode copy")
    args = ap.parse_args()
    aug = Path(args.code) / "mmseg/datasets/transforms/instance_tampered_aug.py"
    s = aug.read_text()

    # a) constructor accepts p_real
    s = s.replace(
        "    def __init__(self, num_sample,max_attempts = 50,allow_overlap=False,rotate_deg = 0,\n"
        "                 scale_range = (1,1),p_no_aug=0.3):",
        "    def __init__(self, num_sample,max_attempts = 50,allow_overlap=False,rotate_deg = 0,\n"
        "                 scale_range = (1,1),p_no_aug=0.3,p_real=0.0):")
    s = s.replace("        self.p_no_aug = p_no_aug",
                  "        self.p_no_aug = p_no_aug\n        self.p_real = p_real", 1)

    # b) with probability p_real, keep the released (binary) annotation
    old_comment = ("        # if random.random() < self.p_no_aug:\n"
                   "        #     results['gt_seg_map'] = np.zeros((H, W), dtype=mask.dtype)\n"
                   "        #     results['det_label'] = 0\n"
                   "        #     return results")
    new_real = ("        if self.p_real > 0 and random.random() < self.p_real:\n"
                "            out = np.full(mask.shape, 255, dtype=np.uint8)\n"
                "            valid = mask != 255\n"
                "            out[valid] = (mask[valid] > 0).astype(np.uint8)\n"
                "            results['gt_seg_map'] = out\n"
                "            results['det_label'] = int(out.max() > 0)\n"
                "            return results")
    if old_comment not in s:
        raise SystemExit("p_no_aug block not found; patch may already be applied")
    s = s.replace(old_comment, new_real, 1)

    # c) Mix class forwards p_real
    s = s.replace("                 scale_range=(0.9, 1.1),\n                 p_no_aug=0.3):",
                  "                 scale_range=(0.9, 1.1),\n                 p_no_aug=0.3,\n                 p_real=0.0):")
    s = s.replace("            scale_range=scale_range,\n            p_no_aug=p_no_aug\n        )",
                  "            scale_range=scale_range,\n            p_no_aug=p_no_aug,\n            p_real=p_real\n        )")
    aug.write_text(s)
    print("patched:", aug, "| p_real present:", "self.p_real" in aug.read_text())


if __name__ == "__main__":
    main()
