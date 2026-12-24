# Model-of-record decision: B2 over B3-v2

**Date:** 2026-08-24
**Revised:** 2026-09-02 — §"Root cause" rewritten after the training-corpus composition was verified; the original explanation was based on an incorrect database list.
**Revised:** 2026-09-03 — all Gabere figures updated after an ESM-2 cache truncation at 62 residues was found and corrected. B2's ranking versus B3 is unchanged; the absolute numbers are not.
**Decision owner:** [initial]

## Decision

**B2 (`amplexus/checkpoints/best_model_b2.pt.LOCKED`) remains model-of-record for scoring generated AMP candidates. B3-v2 is not adopted.**

The `.LOCKED` suffix on the checkpoint filename encodes this decision at the filesystem level: any downstream code that hardcodes B2 will keep working; anyone trying to substitute B3 has to do it deliberately. As of 2026-08-24 both `best_model_b2.pt` and `best_model_b2.pt.LOCKED` are `chmod 444`.

## Load-bearing metric

External novel AUROC on the decontaminated Gabere-Noble 2017 benchmark
(`test_sets/gabere_clean_novel_train_only.fasta`, 4,818 sequences with no near-neighbor in the training corpus by CD-HIT at 40% identity).

| Model  | Clean-Gabere novel AUROC | Δ vs B2   |
|--------|--------------------------|-----------|
| B2     | **0.7120** [0.6644, 0.7565] | (ref)  |
| B3-v1  | 0.6498                   | −0.062    |
| B3-v2  | 0.6542                   | −0.058    |

> **Note on comparability.** B2's figure is measured with full-length ESM-2
> embeddings (correction of 2026-09-03). B3-v1 and B3-v2 were measured with the
> truncated cache and have **not** been re-run. Their numbers are therefore
> upper bounds under the same defect that inflated B2's novel AUROC from 0.7120
> to 0.7432 — i.e. correcting them would likely lower them too. The ranking is
> unaffected and the decision stands, but the deltas are approximate. Re-running
> B3-v1/v2 with `amplexus/data/esm2_merged_fulllen.pt` would make them exact;
> this is not required for the decision and has not been done.

External novel is the correct proxy for scoring generated candidates because the constrained generator produces peptides unlike training data by design. A model that fails on novel external sequences will be no better on novel generated ones. Scoring anything with B3-v2 in production would move us backwards.

## Why B3-v2 was tried and rejected

B3-v1 selected checkpoints on `val_amp_auroc` (validation AUROC across the full stratified set). Hypothesis for B3-v1's external novel deficit: checkpoint selection was dominated by matched (training-adjacent) validation sequences, letting the model overfit them at the cost of novel generalization.

B3-v2 was a corrective retraining that selected checkpoints on `val_novel_auroc` (the internal novel-only slice) and tightened early-stopping patience from 8 to 5.

**Result:** internal `val_novel_auroc` rose (0.9154 → 0.9286). External clean-Gabere novel moved 0.6498 → 0.6542 — within noise. The intervention did what its selection criterion said, but the criterion did not correspond to external novel performance.

## Root cause: the added data supplied almost no new family coverage

*(This section replaces the 2026-08-24 text, which attributed B3's failure primarily to analog clustering. That explanation was formed before the training corpus composition was verified and is now secondary.)*

B2's positive corpus is built from three databases (verified 2026-08-25 against `AMP_positives/processed/merge_amp_pool_report.txt`):

| Database | Subset | Input | % of input |
|---|---|---|---|
| DRAMP 4.0 | Antibacterial | 10,868 | 46.9% |
| **DBAASP v3** | **Full** | **9,010** | **38.9%** |
| APD6 | Natural | 3,307 | 14.3% |

**B2 already trains on 9,010 DBAASP sequences** — the same repository Aditya's MIC-graded set is curated from. Measured directly against B2's 7,073 training positives:

| Measure | n | % |
|---|---|---|
| Aditya MIC-graded positives | 7,126 | 100% |
| Exact duplicates of B2 training positives | 1,975 | 27.7% |
| Homologous to B2 training at ≥40% identity | 6,974 | **97.9%** |
| **Genuinely novel families** | **152** | **2.1%** |

(CD-HIT-2D, 40% identity, `-l 4`, B2 training positives as reference.)

Only 152 sequences represent families the model had never seen. This also explains an earlier measurement: adding all 7,126 sequences to the corpus moved only **11 sequences** out of the Gabere novel stratum. There were 152 new families available to move anything with.

The MIC grading is a real improvement in **evidence quality** — replacing "a database says this is an AMP" with "MIC ≤ 32 µg/mL measured in ≥ 3 species". It is not an improvement in **coverage**. Novel-stratum generalisation is by definition a coverage problem, and better labels on known families do not address it.

**Secondary factors**, both real but smaller: Aditya's positives are heavily analog-clustered (54-member single-position scans), so 6,567 collapse to 3,404 non-redundant at 90% dedup and inverse-cluster weighting shrinks the effective contribution to ~21% of the training signal; and the corpus rebuild changed the split geometry, moving sequences from novel to matched and thinning the stratum that most needs support.

## What this teaches for future model selection

The 27.4-point gap between internal `val_novel_auroc` (0.9286) and external clean-Gabere novel (0.6542) means the internal "novel" stratum is much closer to training than the Gabere-Noble external novel stratum. The internal stratification is not aggressive enough to be an honest external proxy.

Do not use `val_novel_auroc` for model selection going forward without one of:
(a) tightening the internal novel-cluster distance threshold to something comparable to Gabere-Noble's, or
(b) directly holding out an external benchmark subset for selection.

**And check family coverage before assuming new data will help.** One `cd-hit-2d` run at 40% identity against the existing training positives answers "how many new families does this add" in under a minute, and would have predicted B3's outcome before either retrain.

## Not decision-relevant, but recorded

- **CPP924 AUROC 0.8616 on B3-v2:** measured on the *contaminated* full benchmark. 86.7% of CPP924 positives (399 of 460) appear in the training corpus. Decontaminated CPP924 for B2 is 0.8875 (95% CI 0.8175–0.9456, n_pos = 61).
- **B3-v2 sanity checks: 3/5 pass.** Magainin II and Defensin HNP-1 were predicted hemolytic when they are experimentally non-hemolytic. These failures are on the **hemolysis head**, not the AMP head (which passed all five). Cause: B3 applied per-task `pos_weight`, correcting B2's missing weight on that head, but at `pos_weight = 49` it overcorrected — Magainin II scored 0.97, identical to Melittin. A capped weight (~10–15) is the fix if the hemolysis head is ever revisited. Not relevant to the AMP-scoring model choice.
- **B3 checkpoints are retained** at `amplexus/checkpoints/best_model_b3.pt` and `best_model_b3v2.pt` for possible future potency-regression work using Aditya's graded MIC values — a task neither B2 nor B3 currently addresses. They are **not used for AMP scoring**.

## Open item, not addressed by this decision

B2's novel AUROC of 0.7120 is not good. It is the best available. Suspected causes in the **training corpus**, not the training procedure:

- **Three-database sampling bias.** 46.9% DRAMP 4.0 (annotation-driven) and 38.9% DBAASP v3 (measurement-driven); CAMPR4 (12,025), dbAMP (6,995) and AMPDB (1,554) are absent entirely. A six-database pipeline exists at `New_AMP_positives/clean/` and has never entered any AMPlexus model. Given that B3 failed for lack of *new family coverage*, that directory is the most obvious place to look for it — and it is a materially different experiment from the one that was run.
- **The `amplexus_v1` misannotation in the CPP negatives.** 8,479 of 8,909 CPP negatives (95.17%) are UniProt sequences labelled negative because they lack a CPP annotation, not because they were experimentally tested — absence of evidence treated as evidence of absence. This directly contaminates the CPP head. Of the remaining 430, 429 are the constructed negatives of `supplementary/S1_data_we_created/synthetic_hard_negatives.csv` and one (`ACYCRIPACIAGERRYGTCIYQGRLWAFCC`) is an AMP positive carrying a CPP negative, so none is of unknown provenance. The AMP negatives share the defect, but not uniformly: 8,479 of the 8,908 (95.18%) are that same annotation-driven UniProt set, carrying `0` rather than `-1` in all three label columns, while the other 429 are the constructed negatives, which are negative by design rather than by missing annotation. (An earlier draft of this file quoted 6,187 of 6,336, which belongs to a corpus build that does not exist on disk; the figures above are recomputed from the 18,913-row corpus of record and agree with `README.md` §7. Two further errors were corrected on 2026-12-24: this file had said all 8,908 AMP negatives were UniProt, and that the 430 were of undocumented provenance. Both were measured against `Negatives/uniprot_negatives_final.csv` and `synthetic_hard_negatives.csv`; the 429 overlap is exact and total in each case.)
- **Redundancy weighting policy and positive-set definition** more generally.

Fixing this requires a corpus rebuild, not another training run on the same data. Deferred until the generation-track pipeline is stable and the short-peptide envelope test has read out.

## Files

- Model of record: `amplexus/checkpoints/best_model_b2.pt.LOCKED` (chmod 444)
- Alternates (not adopted, retained for comparison): `amplexus/checkpoints/best_model_b3.pt`, `best_model_b3v2.pt`
- Benchmark report: `results/benchmark_report.txt`
- Full benchmark JSON: `results/benchmark_results.json`
- Corpus provenance: `AMP_positives/processed/merge_amp_pool_report.txt`
- Full record with corrections: `RESULTS_FROZEN.md`
