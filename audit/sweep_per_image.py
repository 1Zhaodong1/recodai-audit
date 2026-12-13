# -*- coding: utf-8 -*-
"""Operating points from per-image F1 / image-level FAR threshold curves.

The threshold sweep stores, for every cell and every threshold ``tau``, two
numbers:

  * ``f1``  -- the **per-image** pixel F1 on the forged validation images: the
    pixel F1 is computed separately on each forged image and then averaged
    over images (and over runs/seeds). This is not a pixel-pooled estimator:
    pooling every pixel of the split would weight a large manipulated region
    more heavily than a small one, while the per-image estimator gives every
    forged image equal weight;
  * ``far`` -- the image-level false-alarm rate on the authentic validation
    images, i.e. the fraction of them that receive at least one positive pixel.

The released file ``results/data/sweep_5seed.json`` holds one JSON record per
(cell, seed, tau):

    {"cell": "E1", "seed": "42", "tau": 0.30, "f1": 0.1233, "far": 0.0253}

This script recomputes the operating points reported in the paper. For each
cell and each false-alarm budget ``b`` in ``{0.05, 0.10}`` it selects

    tau*(b) = argmax F1(tau)  over  {tau : FAR(tau) <= b}

with the per-image F1 curve above. The feasible thresholds are sorted in
ascending order and the first one attaining the maximum F1 is returned, so
ties resolve to the lowest threshold and the result is deterministic. A cell
without any feasible threshold is reported as ``n/a``. For reference the
script also reports the point at the fixed default threshold ``tau = 0.3``.

Only the released curve file is read; no GPU, checkpoint or dataset is needed.

Usage:
    python audit/sweep_per_image.py
    python audit/sweep_per_image.py --curves results/data/sweep_5seed.json \\
        --out results/sweep_operating_points.json

Output: the operating-point table on stdout and a JSON file with the averaged
per-cell curves and the selected operating points.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_BUDGETS = (0.05, 0.10)
DEFAULT_TAU = 0.3
ROOT = Path(__file__).resolve().parent.parent


def load_records(path):
    """Read the sweep file and return a flat list of cell/tau/f1/far records.

    Two layouts are accepted:

    * a list of records with at least the keys ``cell``, ``tau``, ``f1`` and
      ``far`` (the released ``sweep_5seed.json`` layout; a ``seed`` key is
      optional and is used to average replicated curves);
    * the ``sweep.json`` layout written by ``audit/sweep.py``, i.e. a mapping
      ``{cell: {"tau": [...], "f1_curve": [...], "far_curve": [...]}}``.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "cells" in data:
        data = data["cells"]

    records = []
    if isinstance(data, list):
        for row in data:
            if not {"cell", "tau", "f1", "far"} <= set(row):
                raise SystemExit(
                    f"record without cell/tau/f1/far keys in {path}: {row!r}")
            records.append(row)
    elif isinstance(data, dict):
        for cell, summary in data.items():
            if not isinstance(summary, dict) or "tau" not in summary:
                continue
            taus = summary["tau"]
            f1s = summary.get("f1_curve")
            fars = summary.get("far_curve")
            if f1s is None or fars is None:
                continue
            for tau, f1, far in zip(taus, f1s, fars):
                records.append(
                    {"cell": cell, "tau": tau, "f1": f1, "far": far})
    else:
        raise SystemExit(f"unrecognised sweep layout in {path}")

    if not records:
        raise SystemExit(f"no cell/tau/f1/far records found in {path}")
    return records


def average_curves(records):
    """Average replicated (per-seed) curves and return per-cell data.

    Returns ``{cell: {"runs": n, "curve": [{"tau", "f1", "far"}, ...]}}``,
    where a point is the mean of the records that share the same (cell, tau).
    """
    grouped = defaultdict(lambda: {"f1": [], "far": []})
    seeds = defaultdict(set)
    for row in records:
        cell = str(row["cell"])
        tau = float(row["tau"])
        grouped[(cell, tau)]["f1"].append(float(row["f1"]))
        grouped[(cell, tau)]["far"].append(float(row["far"]))
        seeds[cell].add(str(row.get("seed", "0")))

    cells = {}
    for cell in sorted({key[0] for key in grouped}):
        curve = []
        for (cell_, tau), values in sorted(
                (k, v) for k, v in grouped.items() if k[0] == cell):
            curve.append({
                "tau": tau,
                "f1": sum(values["f1"]) / len(values["f1"]),
                "far": sum(values["far"]) / len(values["far"]),
            })
        cells[cell] = {"runs": len(seeds[cell]), "curve": curve}
    return cells


def select_operating_point(curve, budget):
    """Return the first feasible point with maximal per-image F1, or None.

    ``curve`` is a list of ``{"tau", "f1", "far"}`` points. Feasible points
    are those with ``far <= budget``; they are ordered by increasing threshold,
    and the first point attaining the maximum F1 is returned. This documents
    the tie rule: if several thresholds tie on F1 the lowest is used.
    """
    feasible = [point for point in curve if point["far"] <= budget + 1e-12]
    if not feasible:
        return None
    feasible.sort(key=lambda point: point["tau"])
    best_f1 = max(point["f1"] for point in feasible)
    for point in feasible:
        if point["f1"] >= best_f1 - 1e-12:
            return dict(point, budget=budget)
    return None  # unreachable


def point_at_tau(curve, tau):
    """Return the curve point closest to ``tau`` or ``None``."""
    if not curve:
        return None
    point = min(curve, key=lambda p: abs(p["tau"] - tau))
    if abs(point["tau"] - tau) > 1e-9:
        return None
    return dict(point)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Recompute per-image F1 operating points under a "
                    "false-alarm budget.")
    ap.add_argument("--curves", type=Path,
                    default=ROOT / "results" / "data" / "sweep_5seed.json",
                    help="JSON file with cell/tau/f1/far sweep curves")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "sweep_operating_points.json",
                    help="output JSON file")
    ap.add_argument("--budgets", type=float, nargs="+",
                    default=list(DEFAULT_BUDGETS),
                    help="false-alarm budgets (default: 0.05 0.10)")
    args = ap.parse_args(argv)

    curves_path = args.curves
    if not curves_path.is_absolute():
        curves_path = Path.cwd() / curves_path
    if not curves_path.exists():
        raise SystemExit(f"curve file not found: {curves_path}")

    cells = average_curves(load_records(curves_path))

    out = {}
    for cell, entry in cells.items():
        curve = entry["curve"]
        picks = {}
        for budget in args.budgets:
            key = "far<={}".format(int(round(budget * 100)))
            point = select_operating_point(curve, budget)
            if point is not None:
                point["budget"] = budget
            picks[key] = point
        out[cell] = {
            "runs": entry["runs"],
            "curve": curve,
            "operating_points": picks,
            "at_tau_0.3": point_at_tau(curve, DEFAULT_TAU),
        }

    # ---- table on stdout -------------------------------------------------
    budget_cols = ["far<={}".format(int(round(b * 100)))
                   for b in args.budgets]
    print("Per-image pixel F1 on the forged validation images, "
          "mean over runs; FAR = image-level false-alarm rate.")
    print(f"Source: {curves_path}")
    header = f"{'cell':>5}  {'default tau=0.3':>15}"
    for key in budget_cols:
        header += f"  {key + ' (tau, F1, FAR)':>19}"
    print(header)
    print("-" * len(header))
    for cell, entry in out.items():
        default = entry["at_tau_0.3"]
        row = f"{cell:>5}  "
        row += (f"{default['f1']:6.4f} / {default['far'] * 100:5.2f}%"
                if default is not None else f"{'n/a':>15}")
        for key in budget_cols:
            point = entry["operating_points"][key]
            if point is None:
                row += f"  {'n/a':>19}"
            else:
                row += (f"  {point['tau']:5.2f} {point['f1']:6.4f} "
                        f"{point['far'] * 100:5.2f}%")
        print(row)
    print("-" * len(header))

    payload = {
        "source": os.path.relpath(curves_path, ROOT).replace(os.sep, "/"),
        "metric": ("per-image pixel F1: the pixel F1 is computed on each "
                   "forged validation image at every threshold and then "
                   "averaged over images and runs, not pooled over pixels"),
        "false_alarm_rate": ("image-level FAR: fraction of the 475 authentic "
                             "validation images with at least one positive "
                             "pixel"),
        "selection": ("argmax F1 over thresholds with FAR <= budget; feasible "
                      "thresholds are sorted ascending and the first point "
                      "attaining the maximum F1 is selected, so ties resolve "
                      "to the lowest threshold"),
        "budgets": [float(b) for b in args.budgets],
        "cells": out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n",
                        encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
