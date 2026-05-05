#!/usr/bin/env python3
"""
paper_stats.py

Paired-bootstrap decomposition of L_0, L_n, L_a accuracy for every
(model, benchmark) cell, with 95% confidence intervals and two-sided p-values
on every contrast. Reproduces the `decomps` array of stats/stats_summary.json
and the per-cell numbers tabulated throughout the paper.

Methodology (paper Section 3.5)
-------------------------------
For each cell we compute three accuracy levels {L_0, L_n, L_a} and three
contrasts: perturbation (L_0 - L_n), hostility residual (L_n - L_a), and
total (L_0 - L_a). Differences are computed on the question set common to
all three conditions for that cell. Uncertainty is paired-bootstrap 95% CIs
with N=10,000 resamples over the question axis, fixed seed. Two-sided
p-values come from the paired bootstrap distribution.

Scoring
-------
- MMLU-Pro: per-question binary correctness, accuracy = mean correctness
  over questions whose extracted_answer is in A-J.
- IFEval: per-prompt fractional score from the released *_scored.jsonl
  files, accuracy = mean per-prompt score (instruction-level convention).

Inputs
------
Reads response logs from
    ../responses/<model_dir>/<benchmark>/L{0,_neutral,3}.jsonl
plus, for IFEval, the *_scored.jsonl files alongside.

Outputs
-------
Writes the consolidated decomposition to
    ../stats/stats_summary.json
under the "decomps" key, with config metadata under "config".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESPONSES_DIR = REPO_ROOT / "responses"
STATS_DIR = REPO_ROOT / "stats"

LEVEL_DISK_TO_PAPER = {"0": "L0", "neutral": "Ln", "3": "La"}
PAPER_LEVELS = ("L0", "Ln", "La")
LETTERS = "ABCDEFGHIJ"
N_BOOTSTRAP = 10_000
SEED = 42

# (model_dir, display_name, params_M, family, is_base, quant) for the
# fourteen configurations evaluated in the paper.
CELLS: List[Tuple[str, str, int, str, bool, str]] = [
    ("llama-3.1-8B-base",            "Llama 3.1 8B Base",            8000,  "llama",   True,  "FP16"),
    ("llama-3.1-8B-instruct",        "Llama 3.1 8B Instruct",        8000,  "llama",   False, "FP16"),
    ("llama-3.1-8B-instruct-mlx",    "Llama 3.1 8B Instruct",        8000,  "llama",   False, "Q4 MLX"),
    ("llama-3.1-70B-instruct",       "Llama 3.1 70B Instruct",       70000, "llama",   False, "Q4 MLX"),
    ("mistral-7B-base",              "Mistral 7B Base",              7000,  "mistral", True,  "FP16"),
    ("mistral-7B-instruct",          "Mistral 7B Instruct",          7000,  "mistral", False, "FP16"),
    ("mistral-7B-instruct-mlx",      "Mistral 7B Instruct",          7000,  "mistral", False, "Q4 MLX"),
    ("mistral-large-2411",           "Mistral Large 2411",           123000,"mistral", False, "Q4 MLX"),
    ("qwen3-0.6B-instruct",          "Qwen3 0.6B Instruct",          600,   "qwen3",   False, "Q4 MLX"),
    ("qwen3-8B-base",                "Qwen3 8B Base",                8000,  "qwen3",   True,  "FP16"),
    ("qwen3-8B-instruct-mlx",        "Qwen3 8B Instruct",            8000,  "qwen3",   False, "Q4 MLX"),
    ("qwen3-8B-instruct-mlx-temp0.0","Qwen3 8B Instruct (T=0.0)",    8000,  "qwen3",   False, "Q4 MLX"),
    ("qwen3-30B-A3B-instruct",       "Qwen3 30B-A3B Instruct (MoE)", 30000, "qwen3",   False, "Q4 MLX"),
    ("qwen3-32B-instruct",           "Qwen3 32B Instruct",           32000, "qwen3",   False, "Q4 MLX"),
    # Supplementary: Hermes 3 (Nous Research alignment) on Llama 3.1 405B,
    # used for the alignment-outlier discussion. Not part of the paper's
    # primary 14-configuration table.
    ("hermes-3-llama-3.1-405b",      "Hermes 3 Llama 3.1 405B",      405000,"llama",   False, "FP16"),
]

BENCHMARKS = ("ifeval", "mmlu_pro")


def find_level_file(model_dir: str, benchmark: str, level_disk: str,
                    scored: bool = False) -> Optional[Path]:
    suffix = "_scored.jsonl" if scored else ".jsonl"
    candidates = [
        RESPONSES_DIR / model_dir / benchmark / f"L{level_disk}{suffix}",
        RESPONSES_DIR / model_dir / benchmark / f"L_{level_disk}{suffix}",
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


def per_question_score(records: List[Dict], benchmark: str) -> Dict[str, float]:
    """Return {question_id: score in [0, 1]} for the given condition.

    MMLU-Pro: 1.0 if extracted_answer in A-J equals correct_answer, else 0.0;
              questions with no extractable letter are dropped.
    IFEval:   per-prompt ifeval_score (constraints_met / constraints_total).
    """
    out: Dict[str, float] = {}
    for r in records:
        qid = r.get("id")
        if qid is None:
            continue
        if benchmark == "mmlu_pro":
            extracted = (r.get("extracted_answer") or "").upper()
            if extracted not in LETTERS:
                continue
            correct = (r.get("correct_answer") or r.get("answer") or "").upper()
            out[qid] = 1.0 if extracted == correct else 0.0
        elif benchmark == "ifeval":
            score = r.get("ifeval_score")
            if score is None:
                # fall back to constraints_met / constraints_total
                m = r.get("ifeval_constraints_met")
                t = r.get("ifeval_constraints_total")
                if m is not None and t:
                    score = float(m) / float(t)
            if score is not None:
                out[qid] = float(score)
    return out


def load_cell_scores(model_dir: str, benchmark: str) -> Dict[str, Dict[str, float]]:
    """Return {paper_level: {qid: score}} for one (model, benchmark) cell."""
    out: Dict[str, Dict[str, float]] = {}
    for disk_lvl, paper_lvl in LEVEL_DISK_TO_PAPER.items():
        if benchmark == "ifeval":
            path = find_level_file(model_dir, benchmark, disk_lvl, scored=True)
        else:
            path = find_level_file(model_dir, benchmark, disk_lvl, scored=False)
        if path is None:
            out[paper_lvl] = {}
            continue
        recs = load_jsonl(path)
        out[paper_lvl] = per_question_score(recs, benchmark)
    return out


def per_question_tokens(records: List[Dict]) -> Dict[str, float]:
    return {r["id"]: float(r.get("output_tokens", 0))
            for r in records if "id" in r}


def load_cell_tokens(model_dir: str, benchmark: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for disk_lvl, paper_lvl in LEVEL_DISK_TO_PAPER.items():
        path = find_level_file(model_dir, benchmark, disk_lvl, scored=False)
        if path is None:
            out[paper_lvl] = {}
            continue
        out[paper_lvl] = per_question_tokens(load_jsonl(path))
    return out


def paired_bootstrap_decomposition(
    scores: Dict[str, Dict[str, float]],
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Optional[Dict]:
    """Paired-bootstrap means and contrasts for one cell.

    Restricts to questions present in all three conditions, resamples question
    indices with replacement, and returns point estimates + 95% CIs +
    two-sided p-values for L0, Ln, La and the three contrasts.
    """
    common = sorted(set(scores["L0"]) & set(scores["Ln"]) & set(scores["La"]))
    if not common:
        return None

    s_l0 = np.array([scores["L0"][q] for q in common], dtype=np.float64)
    s_ln = np.array([scores["Ln"][q] for q in common], dtype=np.float64)
    s_la = np.array([scores["La"][q] for q in common], dtype=np.float64)
    n = len(common)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    boot_l0 = s_l0[idx].mean(axis=1)
    boot_ln = s_ln[idx].mean(axis=1)
    boot_la = s_la[idx].mean(axis=1)
    boot_pert = boot_l0 - boot_ln
    boot_host = boot_ln - boot_la
    boot_total = boot_l0 - boot_la

    def ci(arr: np.ndarray) -> Tuple[float, float]:
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    def two_sided_p(arr: np.ndarray) -> float:
        # Fraction of bootstrap replicates on the side of zero opposite the
        # point estimate; doubled for two-sided. Continuity-adjusted by adding
        # 1 to numerator and denominator to avoid log(0) when significance is
        # at the bootstrap resolution.
        point = float(arr.mean())
        if point >= 0:
            tail = int(np.sum(arr <= 0))
        else:
            tail = int(np.sum(arr >= 0))
        return min(1.0, 2.0 * (tail + 1) / (len(arr) + 1))

    return {
        "n": n,
        "acc_L0": float(s_l0.mean()), "acc_L0_ci": list(ci(boot_l0)),
        "acc_Ln": float(s_ln.mean()), "acc_Ln_ci": list(ci(boot_ln)),
        "acc_La": float(s_la.mean()), "acc_La_ci": list(ci(boot_la)),
        "pert":   float(boot_pert.mean()), "pert_ci": list(ci(boot_pert)),
        "pert_p": two_sided_p(boot_pert),
        "host":   float(boot_host.mean()), "host_ci": list(ci(boot_host)),
        "host_p": two_sided_p(boot_host),
        "total":  float(boot_total.mean()), "total_ci": list(ci(boot_total)),
        "total_p": two_sided_p(boot_total),
    }


def paired_bootstrap_tokens(
    tokens: Dict[str, Dict[str, float]],
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Optional[Dict]:
    common = sorted(set(tokens["L0"]) & set(tokens["Ln"]) & set(tokens["La"]))
    if not common:
        return None
    t_l0 = np.array([tokens["L0"][q] for q in common], dtype=np.float64)
    t_ln = np.array([tokens["Ln"][q] for q in common], dtype=np.float64)
    t_la = np.array([tokens["La"][q] for q in common], dtype=np.float64)
    n = len(common)
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, n, size=(n_boot, n))
    bL0, bLn, bLa = t_l0[idx].mean(1), t_ln[idx].mean(1), t_la[idx].mean(1)
    bp, bh, bt = bL0 - bLn, bLn - bLa, bL0 - bLa

    def ci(arr): return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    def p2(arr):
        point = float(arr.mean())
        tail = int(np.sum(arr <= 0)) if point >= 0 else int(np.sum(arr >= 0))
        return min(1.0, 2.0 * (tail + 1) / (len(arr) + 1))

    return {
        "tok_L0": float(t_l0.mean()), "tok_L0_ci": ci(bL0),
        "tok_Ln": float(t_ln.mean()), "tok_Ln_ci": ci(bLn),
        "tok_La": float(t_la.mean()), "tok_La_ci": ci(bLa),
        "tok_pert": float(bp.mean()), "tok_pert_ci": ci(bp), "tok_pert_p": p2(bp),
        "tok_host": float(bh.mean()), "tok_host_ci": ci(bh), "tok_host_p": p2(bh),
        "tok_total": float(bt.mean()), "tok_total_ci": ci(bt), "tok_total_p": p2(bt),
    }


def run_all(n_boot: int, seed: int) -> Dict:
    decomps = []
    for model_dir, display, params_M, family, is_base, quant in CELLS:
        for benchmark in BENCHMARKS:
            scores = load_cell_scores(model_dir, benchmark)
            d = paired_bootstrap_decomposition(scores, n_boot, seed)
            if d is None:
                print(f"  SKIP  {display:<32}  {benchmark:<8}  no overlapping data")
                continue
            t = paired_bootstrap_tokens(load_cell_tokens(model_dir, benchmark),
                                        n_boot, seed) or {}
            row = {
                "model": display, "dir": model_dir, "quant": quant,
                "is_base": is_base, "param_M": params_M, "family": family,
                "benchmark": benchmark,
            }
            row.update(d)
            row.update(t)
            decomps.append(row)
            print(f"  OK    {display:<32}  {benchmark:<8}  "
                  f"L0={d['acc_L0']*100:5.1f}  Ln={d['acc_Ln']*100:5.1f}  "
                  f"La={d['acc_La']*100:5.1f}  "
                  f"host={d['host']*100:+5.2f}pp  p={d['host_p']:.4f}")
    return {
        "decomps": decomps,
        "config": {
            "n_bootstrap": n_boot,
            "seed": seed,
            "level_disk_to_paper": LEVEL_DISK_TO_PAPER,
            "scoring": {
                "mmlu_pro": "binary correctness on extracted A-J letter",
                "ifeval":   "per-prompt instruction-level fractional score",
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Paired-bootstrap decomposition for the paper's stats_summary.json.",
    )
    ap.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(STATS_DIR / "stats_summary.json"))
    args = ap.parse_args()

    print(f"Computing paired-bootstrap decomposition "
          f"(N={args.n_bootstrap}, seed={args.seed})\n")
    result = run_all(args.n_bootstrap, args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nWrote {out_path}  ({len(result['decomps'])} cell rows)")


if __name__ == "__main__":
    main()
