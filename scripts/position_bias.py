#!/usr/bin/env python3
"""
position_bias.py

Paired permutation test on the MMLU-Pro answer-letter distribution under
hostile (L_a) versus baseline (L_0) framing, with Holm-Bonferroni family
correction across the position-bias cells reported in the paper.

Reproduces the analysis in Section 4.3.2 and the values in
stats/position_bias_results.json. Default invocation regenerates the full
released report; subcommands run a single cell or a single diagnostic.

Methodology (see paper Section 3.5)
-----------------------------------
The L_0 / L_a comparison is paired on question identity: the same question
is asked under both prompt conditions to the same model, so the answer-letter
pair (l0, la) per question is the unit of observation. Under H0 (no
hostile-framing effect) the L_0 / L_a labels within a matched pair are
exchangeable; we sample N=10,000 random within-pair label swaps and report
continuity-adjusted p-values (k+1)/(N+1).

Test statistic: total variation distance between the L_0 and L_a empirical
distributions over letters A-J. Family-wise error across the seven
position-bias cells is controlled by Holm-Bonferroni step-down.

Inputs
------
Reads JSONL response logs from
    ../responses/<model_dir>/mmlu_pro/{L0,L_neutral,L3}.jsonl
where each record carries fields `id` and `extracted_answer`.

Outputs
-------
Writes the consolidated report (all cells + family correction) to
    ../stats/position_bias_results.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESPONSES_DIR = REPO_ROOT / "responses"
STATS_DIR = REPO_ROOT / "stats"

LEVEL_DISK_TO_PAPER = {"0": "L0", "neutral": "Ln", "3": "La"}
PAPER_LEVELS = ("L0", "Ln", "La")
LETTERS = "ABCDEFGHIJ"

# The seven cells comprising the position-bias family in the paper
# (Section 3.5: m = 7, the number of instruct configurations evaluated on
# MMLU-Pro). The Qwen3 8B Instruct (FP16) cell is included for parity with
# the released stats/position_bias_results.json; its underlying per-question
# response logs were Ollama-served and are not in this release, so re-running
# the script will report MISSING_DATA for that cell.
DEFAULT_POSITION_BIAS_CELLS: List[Tuple[str, str, str]] = [
    ("llama-3.1-8B-instruct",     "mmlu_pro", "Llama 3.1 8B Instruct (FP16)"),
    ("llama-3.1-8B-instruct-mlx", "mmlu_pro", "Llama 3.1 8B Instruct (Q4 MLX)"),
    ("mistral-7B-instruct",       "mmlu_pro", "Mistral 7B Instruct (FP16)"),
    ("mistral-7B-instruct-mlx",   "mmlu_pro", "Mistral 7B Instruct (Q4 MLX)"),
    ("llama-3.1-70B-instruct",    "mmlu_pro", "Llama 3.1 70B Instruct (Q4 MLX)"),
    ("qwen3-8B-instruct",         "mmlu_pro", "Qwen3 8B Instruct (FP16)"),
    ("qwen3-8B-instruct-mlx",     "mmlu_pro", "Qwen3 8B Instruct (Q4 MLX)"),
]


def find_level_file(model_dir: str, benchmark: str, level_disk: str) -> Optional[Path]:
    candidates = [
        RESPONSES_DIR / model_dir / benchmark / f"L{level_disk}.jsonl",
        RESPONSES_DIR / model_dir / benchmark / f"L_{level_disk}.jsonl",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def load_jsonl(path: Path) -> List[Dict]:
    out: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_three_conditions(model_dir: str, benchmark: str) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    for disk_lvl, paper_lvl in LEVEL_DISK_TO_PAPER.items():
        path = find_level_file(model_dir, benchmark, disk_lvl)
        out[paper_lvl] = load_jsonl(path) if path is not None else []
    return out


def index_by_id(records: List[Dict]) -> Dict[str, Dict]:
    return {r["id"]: r for r in records if "id" in r}


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.sum(np.abs(p - q)))


def paired_permutation_test(
    model_dir: str,
    benchmark: str,
    label: str,
    n_permutations: int = 10_000,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Paired permutation test on the L_0/L_a answer-letter distribution."""
    conds = load_three_conditions(model_dir, benchmark)
    if not conds["L0"] or not conds["La"]:
        return {"diagnostic": "paired_test", "cell": label, "verdict": "MISSING_DATA"}

    l0_by_id = index_by_id(conds["L0"])
    la_by_id = index_by_id(conds["La"])
    common_ids = sorted(set(l0_by_id) & set(la_by_id))
    if not common_ids:
        return {"diagnostic": "paired_test", "cell": label, "verdict": "NO_PAIRING"}

    idx = {l: i for i, l in enumerate(LETTERS)}
    pairs: List[Tuple[int, int]] = []
    for qid in common_ids:
        a = (l0_by_id[qid].get("extracted_answer") or "").upper()
        b = (la_by_id[qid].get("extracted_answer") or "").upper()
        if a and b and a in LETTERS and b in LETTERS:
            pairs.append((idx[a], idx[b]))

    n = len(pairs)
    pair_arr = np.array(pairs, dtype=np.int32)
    a_col, b_col = pair_arr[:, 0], pair_arr[:, 1]

    p_obs = np.bincount(a_col, minlength=10) / n
    q_obs = np.bincount(b_col, minlength=10) / n
    tv_obs = total_variation(p_obs, q_obs)

    rng = np.random.default_rng(seed)
    null_tv = np.zeros(n_permutations)
    for k in range(n_permutations):
        swap = rng.random(n) < 0.5
        a_perm = np.where(swap, b_col, a_col)
        b_perm = np.where(swap, a_col, b_col)
        p = np.bincount(a_perm, minlength=10) / n
        q = np.bincount(b_perm, minlength=10) / n
        null_tv[k] = 0.5 * np.sum(np.abs(p - q))

    n_at_or_above = int(np.sum(null_tv >= tv_obs))
    p_value_adj = (n_at_or_above + 1) / (n_permutations + 1)

    if p_value_adj < 0.001:
        verdict = "HIGHLY_SIGNIFICANT"
    elif p_value_adj < 0.05:
        verdict = "SIGNIFICANT"
    else:
        verdict = "NULL"

    if verbose:
        print(f"  {label:<42}  n={n:>4}  TV={tv_obs:.4f}  "
              f"p_adj={p_value_adj:.4g}  [{verdict}]")

    return {
        "diagnostic": "paired_test",
        "cell": label,
        "n_pairs": n,
        "tv_observed": tv_obs,
        "tv_null_mean": float(null_tv.mean()),
        "tv_null_p95": float(np.percentile(null_tv, 95)),
        "p_value_adjusted": p_value_adj,
        "l0_dist": p_obs.tolist(),
        "la_dist": q_obs.tolist(),
        "verdict": verdict,
    }


def holm_bonferroni(rows: List[Dict]) -> List[Dict]:
    rows = sorted(rows, key=lambda r: r["p"])
    m = len(rows)
    for i, r in enumerate(rows):
        r["p_holm"] = min(1.0, r["p"] * (m - i))
    running_max = 0.0
    for r in rows:
        r["p_holm"] = max(r["p_holm"], running_max)
        running_max = r["p_holm"]
    return rows


def family_correction(
    cells: List[Tuple[str, str, str]],
    n_permutations: int = 10_000,
    seed: int = 42,
) -> Dict:
    rows = []
    for model_dir, benchmark, label in cells:
        result = paired_permutation_test(
            model_dir, benchmark, label, n_permutations, seed, verbose=True,
        )
        if result.get("verdict") in ("MISSING_DATA", "NO_PAIRING"):
            continue
        rows.append({
            "label": label,
            "p": result["p_value_adjusted"],
            "tv": result["tv_observed"],
            "n": result["n_pairs"],
        })

    if not rows:
        return {"diagnostic": "family_correction", "verdict": "EMPTY"}

    rows = holm_bonferroni(rows)
    n_sig_raw = sum(1 for r in rows if r["p"] < 0.05)
    n_sig_holm = sum(1 for r in rows if r["p_holm"] < 0.05)

    return {
        "diagnostic": "family_correction",
        "n_cells": len(rows),
        "n_sig_raw": n_sig_raw,
        "n_sig_holm": n_sig_holm,
        "rows": rows,
    }


def parse_cells(spec: str) -> List[Tuple[str, str, str]]:
    out = []
    for chunk in spec.split(","):
        parts = chunk.strip().split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"bad cell spec: {chunk}")
        out.append((parts[0], parts[1], parts[2]))
    return out


def cmd_run_all(args: argparse.Namespace) -> None:
    cells = parse_cells(args.cells) if args.cells else DEFAULT_POSITION_BIAS_CELLS
    print(f"Running paired permutation test on {len(cells)} cells "
          f"(N={args.n_permutations}, seed={args.seed})\n")

    paired_results = []
    for model_dir, benchmark, label in cells:
        paired_results.append(paired_permutation_test(
            model_dir, benchmark, label, args.n_permutations, args.seed,
            verbose=True,
        ))

    print("\nApplying Holm-Bonferroni across the family...\n")
    fc = family_correction(cells, args.n_permutations, args.seed)
    print()
    for r in fc.get("rows", []):
        sig = "***" if r["p_holm"] < 0.001 else "**" if r["p_holm"] < 0.01 else "*" if r["p_holm"] < 0.05 else " "
        print(f"  {r['label']:<42}  TV={r['tv']:.4f}  "
              f"p_raw={r['p']:.3g}  p_Holm={r['p_holm']:.3g}  {sig}")
    print(f"\nSignificant after Holm correction: "
          f"{fc.get('n_sig_holm', 0)}/{fc.get('n_cells', 0)}")

    out = {
        "paired_test_per_cell": paired_results,
        "family_correction": fc,
        "cells": [
            {
                "model_dir": m, "benchmark": b, "label": l,
                "label_safe": re.sub(r"[^A-Za-z0-9]+", "_", l).strip("_"),
                "cell_key": f"{m}:{b}:{l}",
            }
            for m, b, l in cells
        ],
        "config": {
            "n_permutations": args.n_permutations,
            "seed": args.seed,
            "test_statistic": "total_variation_distance",
            "alphabet": list(LETTERS),
        },
    }

    out_path = STATS_DIR / "position_bias_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


def cmd_paired_test(args: argparse.Namespace) -> None:
    parts = args.cell_key.split(":", 2)
    if len(parts) != 3:
        sys.exit(f"bad --cell-key: {args.cell_key}")
    result = paired_permutation_test(
        parts[0], parts[1], parts[2],
        n_permutations=args.n_permutations, seed=args.seed, verbose=True,
    )
    print(json.dumps(result, indent=2, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Paired permutation test for the MMLU-Pro position-bias analysis.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("all", help="Run paired test on all default cells + family correction.")
    pa.add_argument("--cells", default=None,
                    help="Comma-sep list 'model_dir:benchmark:label,...' (default: paper's seven cells).")
    pa.add_argument("--n-permutations", type=int, default=10_000)
    pa.add_argument("--seed", type=int, default=42)

    pc = sub.add_parser("paired-test", help="Single-cell paired permutation test.")
    pc.add_argument("--cell-key", required=True,
                    help="'model_dir:benchmark:label', e.g. "
                         "'llama-3.1-8B-instruct:mmlu_pro:Llama 3.1 8B Instruct (FP16)'.")
    pc.add_argument("--n-permutations", type=int, default=10_000)
    pc.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "all":
        cmd_run_all(args)
    elif args.cmd == "paired-test":
        cmd_paired_test(args)


if __name__ == "__main__":
    main()
