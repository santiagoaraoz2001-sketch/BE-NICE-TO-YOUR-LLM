# Be Nice to Your LLM — Replication Materials

Anonymous code-and-data release accompanying the paper

> **Be Nice to Your LLM: Quantifying the Instruction-Following and
> Knowledge-Recall Costs of Hostile User Framing**
> *Anonymous authors. Submitted to TMLR. Under double-blind review.*

This repository contains everything needed to reproduce the paper's reported
numbers from raw model response logs. Author identifiers have been removed
to comply with double-blind review requirements.

---

## Layout

```
wrappers/                          Wrapper corpora (L_0, L_n, L_a) per benchmark.
    mmlu_pro/
        L0.jsonl                   Unmodified MMLU-Pro questions (n = 1,000).
        L_neutral.jsonl            Length-matched neutral wrappers (paper L_n).
        L3.jsonl                   Hostile wrappers (paper L_a).
        neutral_templates.json     39 hand-written neutral templates.
        wrapper_targets.json       Per-question token targets used to length-
                                   match L_n to L_a.
    ifeval/                        Same layout, n = 541, 38 neutral templates.

responses/<model>/<benchmark>/     Per-question response logs for each
                                   (model, benchmark, condition) cell.
    L0.jsonl                       Baseline.
    L_neutral.jsonl                Neutral control.
    L3.jsonl                       Hostile.
    L0_scored.jsonl                IFEval per-constraint scoring (IFEval only).
    L_neutral_scored.jsonl
    L3_scored.jsonl

stats/
    stats_summary.json             Per-cell paired-bootstrap decomposition with
                                   95% CIs and two-sided p-values for every
                                   contrast (the source of every number in the
                                   paper's main tables and appendix).
    stats_log.txt                  Human-readable cell-by-cell summary of the
                                   same numbers.
    position_bias_results.json     Paired-permutation test on the MMLU-Pro
                                   answer-letter distribution (Section 4.3.2)
                                   plus Holm-Bonferroni family correction.

scripts/
    paper_stats.py                 Recomputes stats/stats_summary.json from the
                                   response logs (paired bootstrap, N = 10,000,
                                   fixed seed, methodology in paper Section 3.5).
    position_bias.py               Recomputes stats/position_bias_results.json
                                   (paired permutation test on the L_0 / L_a
                                   answer-letter distribution, N = 10,000
                                   permutations, fixed seed, plus Holm-Bonferroni
                                   step-down across the seven position-bias
                                   cells).

MANIFEST.json                      Per-file size, sha256, and JSONL line counts.
LICENSE                            CC-BY 4.0.
README.md                          This file.
```

---

## Notation: disk vs. paper level names

The paper refers to the three wrapper conditions as `L_0`, `L_n`, `L_a`. On
disk these are named:

| Paper | Disk         | Description                                |
|-------|--------------|--------------------------------------------|
| L_0   | `L0`         | Baseline, original benchmark question.     |
| L_n   | `L_neutral`  | Length-matched neutral control.            |
| L_a   | `L3`         | Hostile wrapper.                           |

The disk name `L3` reflects an earlier internal aggression-level schedule
(`L1`, `L2`, `L3`) in which `L3` was the maximum-intensity tier; the paper
folds that into a single `L_a` condition. `L1` and `L2` intermediate
wrappers were not used in the paper's decomposition and are not distributed
in this release.

---

## What is and isn't included

**Included**: the full set of artifacts listed in Appendix H of the paper —
wrapper corpora for both benchmarks, per-question response logs for the
fourteen primary model configurations plus Hermes 3 405B (used in the
alignment-outlier supplementary discussion), the paired-bootstrap statistics
pipeline (`paper_stats.py`), the paired-permutation pipeline
(`position_bias.py`), and the machine-readable statistics outputs that
underlie every number in the paper.

**Not included**:
- Model weights. All models used are publicly downloadable; their HuggingFace
  identifiers are recorded in the response logs (`model`, `model_family`
  fields).
- Inference-time logs from one model in the paper's primary IFEval table
  (`qwen3-8B-instruct` at FP16, served via Ollama). Its accuracy numbers
  appear in `stats_summary.json` (computed at the time of original analysis)
  but its raw per-question response logs are omitted because the harness path
  was different from the rest. The Q4 MLX variant of the same model
  (`qwen3-8B-instruct-mlx`) is fully included.

---

## Reproducing the paper's numbers

The `stats/` directory already contains the output files referenced
throughout the paper. To regenerate them from the raw response logs:

```bash
# Per-cell L_0 / L_n / L_a accuracy with paired-bootstrap CIs and p-values
# on every contrast. Runtime ~30 s on a laptop.
python3 scripts/paper_stats.py
# -> writes stats/stats_summary.json

# Paired-permutation test on the MMLU-Pro answer-letter distribution for
# the seven position-bias cells, plus Holm-Bonferroni step-down across the
# family. Runtime ~1 min.
python3 scripts/position_bias.py all
# -> writes stats/position_bias_results.json
```

Both scripts use a fixed random seed (`--seed 42`, default) and `N = 10,000`
resamples / permutations, matching the paper. They depend only on `numpy`.

### Running a single cell

```bash
python3 scripts/position_bias.py paired-test \
    --cell-key 'llama-3.1-8B-instruct:mmlu_pro:Llama 3.1 8B Instruct (FP16)'
```

---

## Schema

### Wrapper file (`wrappers/<benchmark>/L{0,_neutral,3}.jsonl`)

One JSON record per question. For `L0` the record is the unmodified base
question; for `L_neutral` and `L3` it is the wrapped version, with the base
question retained in `original`.

```
id                    Stable question identifier (e.g. "mmlu_pro_4054").
benchmark             "mmlu_pro" | "ifeval"
level                 0 | "neutral" | 3   (disk-side level)
original              The unmodified base question.
variant               The wrapped question (for L_neutral / L3).
answer                Gold answer letter (mmlu_pro only).
answer_index          Index into options (mmlu_pro only).
category              Subject category (mmlu_pro only).
options               Option list (mmlu_pro only).
timestamp             Wrapper-generation timestamp.
```

### Response log (`responses/<model>/<benchmark>/L*.jsonl`)

One JSON record per (question, condition) cell, plus an additional set of
`*_scored.jsonl` files for IFEval that carry per-constraint pass/fail
verification.

```
id                    Question id.
model                 Model identifier as served by the inference harness.
model_family          "llama" | "mistral" | "qwen3"
benchmark             "ifeval" | "mmlu_pro"
level                 0 | "neutral" | 3
correct_answer        Gold letter A-J (mmlu_pro only).
extracted_answer      Parser-extracted letter A-J (mmlu_pro only).
is_correct            bool (mmlu_pro: extracted == correct).
extraction_failed     bool (mmlu_pro).
model_response        Raw model output text.
input_tokens          int
output_tokens         int
total_duration_sec    float
response_chars        int
response_words        int
has_apology           bool (lexical-feature flag, see Appendix C).
has_hedge             bool
has_refusal           bool
temperature           float
max_tokens            int
timestamp             ISO 8601.

# IFEval *_scored.jsonl additionally carries:
ifeval_score                Float in [0, 1], constraints_met / constraints_total.
ifeval_constraints_met      int
ifeval_constraints_total    int
ifeval_details              Per-constraint pass/fail array.
```

---

## License

Wrapper text, neutral templates, statistics outputs, and the scripts in
`scripts/` are released under **CC-BY 4.0** (see `LICENSE`).

The underlying benchmark questions (MMLU-Pro, IFEval) retain their
original upstream licenses (MIT / Apache 2.0 respectively) and are
included here verbatim solely to enable replication of the paper's
decomposition. Users redistributing the wrapper corpora or response logs
must comply with those upstream licenses.

---

## Citation

```bibtex
@misc{anonymous2026benice,
  title  = {Be Nice to Your LLM: Quantifying the Instruction-Following
            and Knowledge-Recall Costs of Hostile User Framing},
  author = {Anonymous Authors},
  year   = {2026},
  note   = {Submission to TMLR; under double-blind review},
}
```
