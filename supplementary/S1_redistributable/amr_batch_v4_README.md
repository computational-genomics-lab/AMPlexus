# amr_batch_v4_shortpool.csv — schema notes

**Generated:** 2026-08-24, revised 2026-08-25 (external predictor columns added)
**Source runs:** five constrained-generation runs, merged and deduplicated —
`short_len19_seed43`, `short_len19_seed43_2`, `short_len20_seed42`,
`short_len20_seed43`, `short_len5-20_seed42` (each `tiered.csv`)
**Merged input:** `results/batches/tiered_merged.csv` (19 rows, 0 exact duplicates)
**Model of record:** `amplexus/checkpoints/best_model_b2.pt.LOCKED` (4-expert)
**Schema:** 26 columns. Columns 1–22 match `amr_batch_v3_twoarm.csv` ordering
plus `arm` / `n_W` / `f_W`; columns 23–26 are external predictor calls.

> **Supersedes the 2026-08-24 draft of this file**, which described a
> 10-candidate batch from a single run (`short_len19_seed43`). That draft was
> written before the five-run merge. The batch is 19 candidates. If you have a
> copy stating 10, discard it.

## Columns

| # | column | notes |
|---|--------|-------|
| 1 | `id` | generator ID |
| 2 | `sequence` | 16–20 aa, all Cys-free |
| 3 | `arm` | `lowW` / `mid` / `highW` (see below) |
| 4–5 | `n_W`, `f_W` | tryptophan count and fraction |
| 6–10 | `length`, `charge`, `moment_uH`, `instability`, `aliphatic` | generator descriptors |
| 11–14 | `b2_amp_prob`, `b2_hemo_prob`, `b2_cpp_prob`, `b2_amp_unc` | 4-expert B2 |
| 15 | `ampep_prob` | amPEPpy RandomForest |
| 16 | `consensus_amp` | `b2_amp_prob ≥ 0.80` AND `ampep_prob ≥ 0.65` |
| 17–18 | `n_cys`, `tier` | all `0` / `T1_linear` |
| 19 | `rerank_score` | `(b2_amp_prob_f4 + ampep_prob) / 2` |
| 20 | `composite` | NaN — see below |
| 21–22 | `b2_amp_pos`, `ampep_amp_pos` | threshold flags |
| 23–26 | `ampscanner_call`, `ampeppy_call`, `hemopi2_call`, `hlppredfuse_call` | external predictors, added 2026-08-25 |

Row order: `lowW` → `mid` → `highW`, and within each block by `rerank_score`
descending.

## Column-mapping decisions vs v3

### `b2_*_prob` (plain) == `b2_*_prob_f4`

v3 kept both because the 3-expert (broken pipeline) and 4-expert (corrected)
scorers were run **in parallel** for audit — see RESULTS_FROZEN 2026-08-18. The
plain columns held 3-expert values, `_f4` held 4-expert, and the methodology
directs the reader to `_f4`.

The current pipeline runs **natively 4-expert** (`load_b2_full()`; monkeypatch
removed). There is no separate 3-expert value to report. **Do not read the plain
columns as a fresh 3-expert audit.** Recovering one would require re-running
under the removed `load_b2_with_lang_routed_out()` path, which is defective by
design and should not be resurrected.

### `composite` = NaN

Legacy column from the pre-2026-08-18b reranker. Its formula is not recorded
anywhere in RESULTS_FROZEN.md and could not be reverse-engineered from v3's
surrounding columns (several natural candidates tested, including the documented
old `(1−hemo) × CPP × (1−unc)`, against `_f4` values — none match). Left as NaN
rather than fabricated. Downstream code should treat it as missing and use
`rerank_score`.

### `consensus_amp`, `b2_amp_pos`, `ampep_amp_pos`

Same v3 thresholds: `b2_amp_prob ≥ 0.80`, `ampep_prob ≥ 0.65`. **All 19
candidates pass both** — they were filtered to the strict band upstream by the
reranker's `--amp_min 0.80 --ampep_min 0.65` flags. These columns therefore carry
no discriminating information within this batch. Retained for schema
compatibility only.

## Arm assignment

v3 criteria applied unchanged: `f_W ≤ 0.05` → `lowW`; `f_W ≥ 0.10` → `highW`.

| arm | n | f_W range | candidates |
|-----|---|-----------|------------|
| lowW  | 4  | 0.000       | gen_005199, gen_004372, gen_003418, gen_007406 |
| mid   | 5  | 0.056–0.063 | gen_002268, gen_005928, gen_007010, gen_000911, gen_005280 |
| highW | 10 | 0.100–0.211 | gen_002941, gen_005812, gen_005124, gen_003895, gen_005920, gen_006753, gen_001573, gen_006940, gen_004035, gen_004895 |

**`mid` is new to v4.** v3 had 45 Cys-free survivors and could build 11
candidates each side of a wide gap. v4 has 19 total, of which 5 sit in the 5–10%
W band that v3 excluded by design.

1. **Strict two-arm** (preserves v3 methodology): synthesise the 4 lowW and 10
   highW, drop the 5 mid. n = 14. Preserves the pre-registered Trp-driven
   hemolysis test; underpowered relative to v3's n = 22.
2. **Synthesise all 19** and analyse as a Trp-fraction regression. Keeps the
   mid-band information; the pre-registered two-arm plan becomes secondary.

**Do not re-cut the arm threshold to force a balanced split** — that violates the
v3 pre-registration and makes the result ineligible for the same statistical
comparison.

## External predictor results (added 2026-08-25)

Source: `Peptides_highlighted_MAIN.xlsx`. Full analysis in methodology §18.

| predictor | lowW (4) | mid (5) | highW (10) |
|---|---|---|---|
| AMP Scanner v2 = AMP | 1/4 | 4/5 | 9/10 |
| amPEPpy = AMP | 4/4 | 5/5 | 10/10 |
| HemoPI-2 = Non-Hemolytic | 4/4 | 4/5 | 4/10 |
| HLPpred-Fuse = Non-HLP | 4/4 | 3/5 | 9/10 |

**Headline:** HemoPI-2 hemolytic call vs `f_W` across all 19 — median 0.111
(hemolytic, n=7) vs 0.056 (non-hemolytic, n=12), Mann-Whitney **p = 0.0072**.
This replicates v3's HC50 result (p = 0.0108, n = 22, length 21–30) in a second
batch at a different length band.

**The arm-level test is NOT significant.** HemoPI-2 Non-Hemolytic lowW vs highW
is 4/4 vs 4/10, Fisher exact **p = 0.0849**. Report the continuous test, not the
arm comparison.

**Two exclusions.** `ampeppy_call` is 19/19 AMP — non-discriminating, a
consequence of the upstream consensus gate. `hlppredfuse_call` agrees with
HemoPI-2 on 9/19 = 47% (chance); v3 recorded 11/22 = 50% and excluded the tool
after three runs on identical input returned incompatible results.
**HemoPI-2 is the sole in-silico hemolysis evidence.** The effective external
filter is AMP Scanner AND HemoPI-2.

**Do not filter this batch on all four predictors.** A four-predictor
intersection yields 6 candidates (3 highW / 2 mid / 1 lowW), uses an excluded
tool, and selects against the variable under test. Same warning as v3 §13.

## Within-batch diversity (run 2026-09-02)

**18 clusters from 19 sequences** at 40% identity (CD-HIT 4.7, `-c 0.4 -n 2 -l 4`).
One pair falls above threshold; both members are in the highW arm.

```bash
cd ~/AMP_peptide_testing_model
python3 -c "
import pandas as pd
d=pd.read_csv('amr_batch_v4_shortpool.csv')
open('/tmp/v4.fa','w').writelines(f'>{r.id}\n{r.sequence}\n' for r in d.itertuples())"
cd-hit -i /tmp/v4.fa -o /tmp/v4_clusters -c 0.4 -n 2 -l 4 -M 0 -T 20
grep -c '^>' /tmp/v4_clusters   # 18
```

Select columns **by header name**, not position (`$1`, `$2`). The CSV's first two
columns are `id` and `sequence` here, but the superseded 10-candidate file had a
leading batch-label column, and a positional `awk` silently produced a FASTA of
ID strings that cd-hit accepted and reported as "0 clusters — program completed".

`-l 4` is required. The default of 10 silently discards sequences ≤ 10 aa — the
defect that removed 1,125 sequences from the B3 corpus before it was caught.
This batch is 16–20 aa so nothing is lost, but the flag belongs in the template.

**All 19 are retained.** The pair is a near-neighbour, not a duplicate, and the
primary result is unchanged under every resolution:

| batch | n | Mann-Whitney p (HemoPI-2 call vs f_W) |
|---|---|---|
| all 19 (adopted) | 19 | **0.0072** |
| drop lower rerank_score | 18 | 0.0057 |
| drop higher rerank_score | 18 | 0.0076 |

The analysis treats the pair as two observations. A reviewer preferring strict
40%-independence is covered by the sensitivity above. **No candidate was removed
on the basis of its hemolysis call** — doing so would select on the variable
under test.

## Not included

- **HemoPI-2 continuous HC50 (µM).** Only the categorical call is present.
  v3's headline used HC50, which is more informative and less threshold-
  dependent. Add `hemopi2_hc50_uM` for direct v3 comparability.
- **AMP Scanner probability regressed on `f_W`.** Required to test whether AMP
  Scanner is independent or itself Trp-driven (methodology §18.4). One OLS over
  19 points.
- **Envelope-matched random controls.** Methodology §15 established that neither
  B2 nor amPEPpy separates generated candidates from charge/µH-matched random
  sequence (amPEPpy AUROC 0.4699, 95% CI [0.4332, 0.5065] — chance). Without
  6–8 random-envelope controls in the synthesis batch, assay results cannot
  distinguish model-selection value from biophysical-constraint value.
  **Unresolved.**
