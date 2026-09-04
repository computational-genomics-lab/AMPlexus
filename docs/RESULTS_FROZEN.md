# AMPlexus — Frozen Results (model-of-record: **B2**, frozen ESM-2; Run 4 retained as baseline)

## Baseline: Run 4 (superseded by B2)
- Checkpoint: checkpoints/best_model_run4.pt.LOCKED (== best_model.pt)
- Architecture: 4-expert, frozen ESM-2 650M, 307,876 trainable params
- Best epoch: 15 (early-stopped 23); val AMP AUROC 0.9492

## Internal test — RUN 4 (v3 split, held-out)
- AMP  AUROC 0.9523
- NOTE: B2's internal test AUROC is 0.9549, reported in the B2 section below.
  Do not confuse the two.
- (ablation-pipeline baseline, separate path: 0.9279 — do NOT cross-compare)

## External: Gabere-Noble 2017 — RUN 4 vs RUN 5 (B2 in its own section below)
| Subset  | n     | Run4 AUROC | Run5 AUROC | Δ       |
|---------|-------|------------|------------|---------|
| Full    | 13769 | 0.8767     | 0.8620     | -0.0147 |
| Matched | 9325  | 0.8678     | 0.8465     | -0.0213 |
| Novel   | 4444  | 0.7583     | 0.7709     | +0.0126 |
- Novel AUPRC: Run4 0.368 -> Run5 0.245 (degraded — report alongside AUROC)
- Generalization gap (matched-novel): Run4 0.1095 -> Run5 0.0756
  NOTE: gap shrank by matched dropping, NOT novel rising.

## Uncertainty — RUN 5 (MC-dropout)
- entropy<0.10: acc 0.957 ; entropy>0.30: acc 0.628 ; r=0.376

## Gate weights (near-uniform both runs)
- Run4 lang 0.308, AMP-pos/neg sep 0.017
- Run5 lang 0.330, AMP-pos/neg sep 0.041 (sharper routing)

## Plan A verdict: NEGATIVE
Top-2-layer ESM-2 fine-tune, 21 CPU epochs, loss went negative ~ep19.
Marginal in-distribution gain (+0.004), matched regression (-0.021),
Melittin hemolytic false-negative introduced. Run 4 retained.
deep-AMPpred ref ~0.97 — NOT a performance-competition paper.

## Reference: ToxinPred/dbAMP (Tier-2) NOT downloaded — out of scope this version

## B2 — Per-residue LanguageExpert (BiGRU + attention pool), frozen ESM-2

Internal test (test_v3.csv):
  AMP   AUROC=0.9549  AUPRC=0.9391  F1=0.8636  MCC=0.7652  n=2,414
  CPP   AUROC=0.9697  AUPRC=0.7980
  Hemo  AUROC=0.9643  AUPRC=0.4122  (threshold uncalibrated)

Gabere-Noble 2017:
  full     AUROC=0.8898  AUPRC=0.7536  F1=0.5414  MCC=0.4714
  matched  AUROC=0.8941  AUPRC=0.7984  F1=0.5819  MCC=0.4763
  novel    AUROC=0.7323  AUPRC=0.3568  F1=0.2516  MCC=0.2442

Verdict: matched +0.026 vs Run 4, novel -0.026 vs Run 4. Per-residue helps
in-distribution + homology-matched generalization, hurts truly novel.

## B2 ablation + bootstrap CIs (inference-only, locked checkpoint)

Bootstrap 95% CI (stratified, 1000 resamples):
  matched AUROC 0.8937 [0.8839, 0.9030]
  novel   AUROC 0.7346 [0.6895, 0.7777]   (novel CI upper bound > 0.77 threshold;
                                            novel NOT distinguishable from Run 4 0.7583)

Per-expert ablation ΔAUROC (ablated - full), paired bootstrap 95% CI:
  MATCHED: w/o language -0.071 [-0.081,-0.062] sig | physio -0.013 sig | topo -0.003 sig | chem -0.001 sig
  NOVEL:   w/o language +0.098 [+0.050,+0.146] sig | physio -0.008 ns | topo -0.0005 ns | chem +0.002 sig(trivial)

FINDING: LanguageExpert (ESM-2 per-residue) drives matched gains and HARMS novel
(opposite sign, both significant). Physicochemical experts are a homology-invariant
floor. Routing around language recovers ~0.10 novel AUROC, but the model cannot
detect regime at inference. Path X holds; reported as analysis, no B4.

## Correction 2026-08-18 — three-expert scoring in generation track

`pipeline/score_candidates.py` contained `load_b2_with_lang_routed_out()`, which
monkeypatched `PlexusGate.forward` to drop the LanguageExpert (index 0) at
inference. Present since at least 2026-07-01 (see .bak1). All generation-track
scores produced before 2026-08-18 — including `amr_batch_52_annotated.csv`
(2026-07-02) and all sweep runs — used a three-expert variant, NOT B2.

Model-track results (benchmark.py, ablation_study.py, RESULTS_FROZEN entries
above) are unaffected; they do not import score_candidates.

Additionally, `run_amp_pipeline.sh` hardcoded `--skip_ampep`, leaving
`ampep_prob` empty in every batch under results/batches/. Downstream
`ampep_amp_pos` and `consensus_amp` were therefore False for every row
(NaN > 0.5 == False), i.e. false negatives, not missing values.

Rescored under 4-expert B2: results/amr_626_full4expert.csv
Rebuilt candidate pool:     results/amr_batch_v2_candidates_89.csv
Only 7 of the locked 52 survive a consensus + uncertainty filter.

## Hemolytic head external validation 2026-08-18 (megh 833, DBAASP 7-bac MIC<=128)
Internal (Hemolytik held-out): AUROC 0.9643, F1@0.5 = 0.0
External strata (4-expert B2):
  full_833     n=833 pos=446  AUROC 0.6458  J*=0.1053  F1@J* 0.6659
  label_unseen n=747 pos=389  AUROC 0.6321  J*=0.3190  F1@J* 0.4771
  strict       n=495 pos=234  AUROC 0.6100  J*=0.1035  F1@J* 0.6217
  band_12_30   n=611 pos=304  AUROC 0.7068  J*=0.3190  F1@J* 0.5758
Melittin (canonical hemolytic) hemo_prob = 0.4223 -> false negative at all J*.
CONCLUSION: hemo head does not transfer to independent data. J* unstable across
strata (0.10-0.32). Not deployable as a synthesis gate. Use external predictor.

## Batch v3 two-arm design (pre-registered 2026-08-18)
HYPOTHESIS: 4-expert B2 amp_prob is driven by Trp content (OLS beta=1.64,
p<1e-11, charge null p=0.99). If Trp drives membrane insertion non-selectively,
high-Trp candidates should show lower MIC AND higher hemolysis.
ARMS (n=11 each, Cys-free, matched): highW f_W=0.127, lowW f_W=0.038.
Covariates matched: charge 5.08/4.95, length 25.5/23.6, instability 24.9/27.6,
amp_prob 0.943/0.938, unc 0.212/0.227. NOT matched: ampep_prob 0.774/0.744.
PRE-COMMIT:
  CONFIRM = highW median MIC >=2 dilutions lower across 5 organisms AND
            highW hemolysis materially worse.
  REFUTE  = no MIC separation, or separation favouring lowW.
  NULL    = MIC separates, hemolysis does not (Trp without trade-off).
Analysis: Mann-Whitney on log2 MIC per organism; no post-hoc arm redefinition.

## Batch v3 in-silico hemolysis result 2026-08-18 (revised 2026-08-20)
HemoPI-2 HC50 (uM), n=11/arm:
  highW  median 63.9  mean 61.3 +/- 27.7  range 22.1-114.4
  lowW   median 96.2  mean 92.9 +/- 25.9  range 49.9-126.4
  Mann-Whitney (highW < lowW): U=25, p=0.0108
  Spearman f_W vs HC50: rho=-0.359, p=0.101 (n=22, underpowered vs arm design)
HemoPI-2 "Hemolytic": highW 10/11, lowW 6/11  (verified 2026-08-20)
HLPpred-Fuse: UNRELIABLE - three runs on the same 22 sequences returned
  incompatible results (highW HLP/hemolytic count = 10, 5, and 4 across runs
  on 2026-08-18 and 2026-08-20). Not reproducible; excluded from evidence.
Cross-predictor agreement (HemoPI-2 vs HLPpred-Fuse, 2026-08-20 run): 11/22,
  i.e. chance. The previously recorded 20/22 was computed from a corrupted
  column and is withdrawn. No cross-predictor corroboration is claimed.
SOLE in-silico hemolysis evidence is the HemoPI-2 continuous HC50 result above
  (p=0.0108), which is unaffected by the categorical-label problems.
STATUS: the hemolysis half of CONFIRM is SUPPORTED, not established. Evidence is
  a single predictor (HemoPI-2), n=11/arm, arm-level p=0.0108; the per-peptide
  correlation is not significant (rho=-0.359, p=0.101). HLPpred-Fuse, originally
  reported as corroboration, is withdrawn. Wet-lab hemolysis (protocol below) is
  the confirmatory test for this half as well as the MIC half.
If MIC does not separate -> 4-expert amp_prob selects a liability, not activity.

## Classifier independence — B2 vs amPEPpy (n=626, 2026-08-18)
OLS on sequence composition, all VIF < 2.1 (f_W 1.09, f_hyd 1.16, f_cat 2.10,
charge 1.88, length 1.25):

                     4-expert B2 beta (p)      amPEPpy beta (p)
  f_W (Trp)          +1.640  (p<1e-11)         +0.215  (p=0.155)  ns
  f_hyd              +0.013  (p=0.920)  ns     -0.010  (p=0.909)  ns
  f_cat (R+K)        +0.514  (p=0.099)  ns     -1.856  (p<1e-18)
  charge             -0.019  (p=0.162)  ns     +0.066  (p<1e-13)
  length             -0.013  (p=0.001)         -0.014  (p<1e-6)
  R2                  0.116                     --

Spearman rho between the two classifiers over 626 candidates: 0.218.
B2 reads tryptophan, ignores charge. amPEPpy reads charge, ignores tryptophan.
Bulk hydrophobicity null for both. Consensus filtering is therefore a
two-mechanism criterion, not one criterion measured twice.
Supporting: Trp survives residualization on f_hyd (marginal rho 0.429 ->
partial rho 0.334). Base rates comparable: training AMPs 12-30aa mean
f_W=0.0403 vs generated pool 0.0465 (not an artifact of the generator).
R2=0.116 indicates most of B2's signal is not reducible to composition.

## Correction 2026-08-18b — reranker ranked on the CPP head
pipeline/rerank_candidates.py ranked by (1-hemo) * CPP * (1-unc) and did NOT
use b2_amp_prob at all. Rational given the inert three-expert input, but it
meant rerank_score correlated with b2_cpp_prob at r=0.98 — candidates were
ordered by predicted cell penetration, not antimicrobial activity.
FIX: rerank_score = (b2_amp_prob + ampep_prob)/2. Hemo and CPP demoted to
reported covariates, gating off by default. Fatal guard added on all-null
ampep_prob. Inertness warning if amp_prob spans < 0.15.
amPEPpy root cause: requires explicit model path.
  ampep predict -m amPEPpy/amPEP.model -t 20 -i in.fasta -o out.tsv

## Provenance — 626-candidate pool
Source run: run01, seed 42, 2026-07-01T06:59:03Z, n_target 10000, temp 0.7,
length band 12-30, checkpoint best_model_b2.pt.LOCKED.
Novelty: CD-HIT-2D 40% vs all_amp_positives_dedup90.fasta (8,567 seqs).
Traceability audit: 418/626 confirmed from run01; 208 from a run whose
scored_all_scored.csv no longer exists (all 208 contain cysteine).
Batch v3: 22/22 trace to run01; 0/22 from the untraced 208.
Batch v3 internal diversity: CD-HIT 40% -> 22 clusters from 22 sequences.

## Artifact hashes (recorded 2026-08-20)
fba84329b2116e647f131001ec36a286d861e52528fc0916ade564cd33a25630  amplexus/data/esm2_residue_cache.pt
ae4ee2bdae88edc9793af20bca263e7e8b6ba8b54f642f5045a0a5223bd90ca8  amplexus/data/esm2_residue_cache_generated.pt
043c138552130c4712adeca6a6ba0e9603ee0daaf6d2b5a1b93805463eb11ba5  amplexus/checkpoints/best_model_b2.pt.LOCKED
NOTE: the frozen ESM-2 cache was mutated once during a legacy Gabere extension.
Overlay pattern (esm2_residue_cache_generated.pt) adopted since to keep the
frozen artifact immutable.

## Batch v3 assay protocol (pre-committed, MIC half still prospective)
NOTE ON TIMING: the two-arm design and PRE-COMMIT criteria were fixed before
the HemoPI-2/HLPpred-Fuse run, but both occurred on 2026-08-18. The hemolysis
half of CONFIRM is therefore reported, not prospective. The MIC half is the
only genuinely open prediction; its protocol is fixed below before synthesis.

PANEL (5 organisms, reference strains):
  Escherichia coli          ATCC 25922
  Staphylococcus aureus     ATCC 29213
  Klebsiella pneumoniae     ATCC BAA-1705
  Acinetobacter baumannii   ATCC BAA-1605
  Pseudomonas aeruginosa    ATCC 27853

METHOD: broth microdilution, CLSI M07, cation-adjusted Mueller-Hinton broth,
inoculum 5e5 CFU/mL, 96-well polypropylene plates (peptide adsorption),
2-fold series 128 -> 0.5 uM, 18-20 h at 35 C, MIC = lowest concentration with
no visible growth. Minimum 3 biological replicates; report median.
CONTROLS: melittin (hemolytic reference), colistin or LL-37 (AMP positive),
growth control, sterility control, DMSO vehicle if used for solubilisation.

HEMOLYSIS (wet-lab): human RBC, 4% v/v suspension, same 2-fold series,
1 h at 37 C, A540; 1% Triton X-100 = 100% lysis, PBS = 0%. HC50 by fit.
Report HC50 and selectivity index (HC50 / MIC) per peptide per organism.

PRIMARY ANALYSIS: Mann-Whitney on log2 MIC, highW vs lowW, per organism.
No pooling across organisms as the primary test; no post-hoc arm redefinition;
no exclusion of peptides that fail to solubilise (report as not-determined).

## Batch v3 batch files
results/amr_batch_v3_twoarm.fasta   22 sequences, Cys-free, 18-30 aa
results/amr_batch_v3_twoarm.csv     per-peptide scores + external predictors
NOTE 2026-08-20: the canonical CSV carries BOTH score sets - b2_amp_prob
(three-expert, retained for audit) and b2_amp_prob_f4 (four-expert, the
values of record; arm means 0.943/0.938 amp_prob, 0.212/0.227 unc). Use the
_f4 columns. A separately-built working copy circulated with only the
three-expert columns; superseded.
HLPpred-Fuse: excluded from evidence (see in-silico hemolysis section above).
RESOLVED 2026-08-20: HemoPI-2 lowW hemolytic count is 6/11 (the earlier 7/11
in this record was an error). Corrected above.


## External-predictor filtering of batch v3 (diagnostic 2026-08-20 — NOT applied)
ampscanner>0.5 19/22 | ampeppy>0.5 22/22 (non-discriminating) |
HemoPI-2 Non-Hemolytic 6/22 | HLPpred Non-HLP 17/22 (excluded from evidence).
All four: 4/22. Criteria 1-3: 4/22.
NOT APPLIED. The 4 survivors split 1 highW / 3 lowW - the filter selects against
tryptophan, the variable under test. Filtering voids the pre-registered two-arm
design. All 22 go to synthesis. Filtered sheets are for inspection only.
File: amr_batch_v3_twoarm_highlighted.xlsx

## Secondary screening pool 2026-08-20 (186 peptides, external predictors only)
Source: All_peptides_generated_filtered_tested.xlsx

CONSTRUCTION: merged tiered.csv across a parameter sweep (values 30,32,...,50);
generation at length bands 5-20 AND 12-30; merged; peptides >25 aa removed
manually; screened with amPEPpy, AMP Scanner v2, HemoPI-2.

DATA INTEGRITY (verified 2026-08-20): 186 rows, ZERO duplicate sequences,
length 18-25 (median 23), 10 Cys-containing / 176 Cys-free.
The 5-20 band contributed little: only 27/186 are under 21 aa. Consistent with
the charge gate — a 5-30 run showed 56.4% of rejections were charge failures.

EXTERNAL SCREEN:
  ampscannerv2>0.5      84/186
  ampeppy>0.5          186/186  (NON-DISCRIMINATING - removes nothing)
  HemoPI-2 Non-Hemolytic 88/186
  ALL THREE: 40/186   (38 Cys-free, 2 Cys-containing)
  pass 2/3: 92   pass 1/3: 54
  The effective filter is TWO criteria (ampscanner AND HemoPI-2), not three.

UPSTREAM CAVEAT: tiered.csv is the output of rerank_candidates.py in its
PRE-2026-08-18b form, which ranked by (1-hemo)*CPP*(1-unc) and never used
b2_amp_prob (rerank_score vs b2_cpp_prob r=0.98). Those runs also carried
--skip_ampep (ampep_prob null, consensus_amp False for every row) and used the
three-expert LanguageExpert-routed-out variant. This pool was therefore
pre-shaped by a CPP-driven strict band before any external screening.

REQUIRED BEFORE USE:
  (a) re-derive from generated.fasta, not tiered.csv
  (b) 4-expert B2 scoring (load_b2_full) + amPEPpy consensus, same basis as the 626
  (c) CD-HIT-2D 40% novelty enforcement vs all_amp_positives_dedup90.fasta
  (d) RESOLVED 2026-08-20: the sweep varied SEED, not thread count. PROVENANCE.txt
      across results/batches/run2nd_time/*/*/ records seeds 30,32,34,36,38,40,42,
      44,46,48,50 (11 distinct). The "*thread" directory names are a misnomer.
      The merge therefore contributed genuinely distinct candidates.
      Each seed was run 2-3x with identical parameters (seeds 44,46,48 = 3 runs;
      the rest = 2); identical parameters give identical output, so the repeats
      are duplicate runs. Effective sample = 11 seed draws, not 25 runs.
      Source directories: run2nd_time (length 12-30, merged_tiered_2nd_12to30length.csv)
      and run3rd_5to20_30to50seeds (length 5-20, merged_tiered_3rd_5to20length.csv).
  Not comparable to batch v3 until (a)-(c) are complete.
File: All_peptides_generated_filtered_tested_highlighted.xlsx


---

## AMENDMENT 2026-08-21 — Gabere benchmark contamination audit

Supersedes the Gabere figures above. **Prior numbers are retained deliberately**: they quantify the contamination and are cited as such in the manuscript, not withdrawn as errors.

### Finding

Gabere-Noble 2017 (13,769 seqs; 2,097 AMP-positive / 11,672 negative) was compiled from the same public repositories (DRAMP, dbAMP, APD, CAMPR4, DBAASP) used to assemble the AMPlexus training corpus. 1,260 Gabere sequences appear verbatim in the training pool; **all 1,260 are Gabere positives**, i.e. 60.1% of the positive class. 803 are in `train.csv` (38.3% of Gabere positives), 164 in `val.csv`, 173 in `test.csv`. `split_40pct_identity.py` contained no benchmark-exclusion step.

57 further sequences are hard label conflicts: labelled `amp=0` in the training corpus and positive in Gabere.

### Effect on reported metrics

| metric | contaminated | clean | comparable? |
|---|---|---|---|
| Gabere full AUROC | 0.8898 | 0.8299 | yes — prevalence-invariant |
| Gabere full AUPRC | 0.7536 | 0.5257 | **no** — prevalence 15.2%→6.7% |
| Gabere full F1 @0.5 | 0.5414 | 0.3085 | **no** — prevalence-dependent |
| Gabere full MCC @0.5 | 0.4714 | 0.3016 | **no** — prevalence-dependent |

Only the AUROC row supports a like-for-like claim.

### Per-expert ablation, clean strata (`train_only` definition)

Strata defined by CD-HIT-2D at 40% identity against `train.csv` (13,478), not the unified pool. matched 7,691 (633+/7,058−); novel 4,818 (204+/4,614−). 50 MC passes, 2,000 paired stratified bootstrap iterations.

| expert removed | Δ matched | 95% CI | Δ novel | 95% CI |
|---|---|---|---|---|
| language | −0.0550 | [−0.0736, −0.0367] | **+0.0840** | [+0.0385, +0.1320] |
| physio | −0.0240 | [−0.0314, −0.0175] | −0.0084 | [−0.0154, −0.0009] |
| topo | −0.0037 | [−0.0050, −0.0025] | −0.0016 | [−0.0033, +0.0000] |
| chem | −0.0011 | [−0.0017, −0.0005] | +0.0014 | [+0.0002, +0.0027] |

Baselines: matched 0.8535, novel 0.7432.

The LanguageExpert sign flip survives decontamination with effect sizes ~14–22% smaller than on contaminated strata (was −0.071 / +0.098). Physio is negative on both strata — homology-invariant. Topo and chem effects are ~0.001–0.004 and are not material despite narrow CIs; the paired bootstrap on correlated scores yields tight intervals routinely and should not be read as importance.

**Not a model recommendation.** The language-ablated variant reaches 0.8272 on novel, above the pre-committed 0.77 threshold. Selecting it would be choosing among configurations on the held-out benchmark. Path X holds: B2 four-expert remains model-of-record; the ablation is reported as a mechanistic result only.

### Comparability warnings

- Run 4 (0.8678/0.7583) and Run 5 (0.8465/0.7709) were measured on contaminated Gabere under the unified-pool stratum definition. They are **not** comparable to 0.8535/0.7432 and must not appear beside them without recomputation.

- Internal test AUROC and Gabere are not independent: 173 Gabere sequences are in `test.csv`.

- `val_novel_auroc` 0.9250 in the B2 checkpoint is the *internal* validation novel stratum, unrelated to Gabere novel.

### Artifact manifest (2026-08-21)

| artifact | bytes | sha256 |
|---|---|---|
| `test_sets/gabere_noble_2017.fasta` | 692,217 | `85b3121d4f6f638dd139faf5e2a79a96b322ef8c35bdfeab1ec666cdbfb1bff8` |
| `test_sets/gabere_clean.fasta` | 635,924 | `4702146f813caff82648065c20041fd01978a227efa47a2aa079a99d005852f6` |
| `test_sets/gabere_leaked_exact.txt` | 36,610 | `46bdc4c5d093ff0edcabd96cd9f30b85eca174f733c9bf31626a95e03a8fb8d9` |
| `test_sets/gabere_label_conflicts.txt` | 1,560 | `e82eaeb8067f6a5a5749d5b60f1b5e3625f46a63e277bf8f726b0f16d312e5e5` |
| `test_sets/gabere_clean_matched_train_only.fasta` | 316,991 | `340a417b73f867fb85a307e441efe148cddca728426d1445b973dc936c23fd2d` |
| `test_sets/gabere_clean_novel_train_only.fasta` | 318,933 | `f2e4c90e0b3e60e82426055a4643455e405c71f5654315b95a03cb4849c2d48d` |
| `test_sets/gabere_clean_matched_unified_pool.fasta` | 336,465 | `560eda46c6915b195d9c7aaa27ff0c8fca38273ae46df0d5077b7f716c478507` |
| `test_sets/gabere_clean_novel_unified_pool.fasta` | 299,459 | `69ddcb2919ad01ce1c09d83df1dac64be9930fedf11375375eb0599776e69d86` |
| `unified/train.csv` | 509,335 | `666117b28a80036cc34df733c347392ee2213cf7da3f54d11e1f9a8cb2256d8f` |
| `unified/val.csv` | 104,983 | `56b84e00c38d26a9347136048628a3440577deb5832d793dcc70c7ff52264678` |
| `unified/test.csv` | 113,597 | `d168da722acbb37bc52fea372a5a9dee558b0c8310e6e9721dede8bae63b7fe4` |
| `unified/amplexus_training_unified.csv` | 727,861 | `a72e2433562697cedd205b4186b3018d56cbb828edd6cde4386784dfc8491ef3` |
| `amplexus/checkpoints/best_model_b2.pt.LOCKED` | 3,226,204 | `043c138552130c4712adeca6a6ba0e9603ee0daaf6d2b5a1b93805463eb11ba5` |
| `amplexus/data/esm2_residue_cache.pt` | 2,867,941,861 | `fba84329b2116e647f131001ec36a286d861e52528fc0916ade564cd33a25630` |
| `amplexus/data/esm2_residue_cache_generated.pt` | 700,207,791 | `c0c496753bcf1acd9063623e65a8b767541b8d6c459fdbafe9601d6766b2fda2` |
| `GABERE_LEAK_AUDIT.json` | 2,057 | `ae5dad20ac7d94407b5123332b1969cbf654247e28d96dad849074d6d3d6d994` |
| `GABERE_LABEL_AUDIT.json` | 500 | `3610ed301637974517af293c8934b6bee20b057627c16439b9249d92b1c66210` |
| `GABERE_STRATA_CLEAN.json` | 340 | `8e3d2a825ca4f10f8d151c92009c0e3ce02ba2b2509fc120172aa104cdcacf7f` |
| `results/ablation_b2_ci_CLEAN_trainonly.json` | 1,517 | `05c659f2eee2acc79cc56c5a91167c551e7f6c70dd522bfbc3bf36fd31243f90` |
| `results/ablation_b2_ci_CLEAN_unifiedpool.json` | 1,515 | `b8c6520af10ea6fd344be9fafcaa69ee148824cdb0dd1c76fcb2ab4790bf72af` |
| `results/threshold_calibration.json` | 2,150 | `b966a99ac7294201701ce41c2b9cd98001399e122fd0f08bea36a35aab79a485` |

Note on `esm2_residue_cache.pt`: this file was mutated once during the Gabere extension prior to freezing, so its hash does not correspond to the state at B2 training time. The hash above is the current artifact and is reproducible from this date forward.





---

## Batch v4 within-batch diversity — 2026-09-02

Run: cd-hit 4.7, -c 0.4 -n 2 -l 4 -M 0 -T 20, on the 19 candidates of
amr_batch_v4_shortpool.csv.

Result: **18 clusters from 19 sequences.** One pair exceeds 40% identity; both
members are in the highW arm. v3 for comparison: 22 clusters from 22 sequences.

**All 19 retained.** The pair is a near-neighbour, not a duplicate, and the
pre-registered primary result is unchanged under every resolution:

  batch                          n    Mann-Whitney p (HemoPI-2 call vs f_W)
  all 19 (ADOPTED)              19    0.0072
  drop lower rerank_score       18    0.0057
  drop higher rerank_score      18    0.0076

The analysis treats the pair as two observations. A reviewer preferring strict
40% independence is covered by the sensitivity above.

**No candidate was removed on the basis of its hemolysis call.** The two members
differ on that call (one Hemolytic, one Non-Hemolytic), so any drop rule keyed to
hemolysis would select on the variable under test. Had a drop been required, the
pre-specified tie-break was rerank_score, which is the existing batch ordering
and independent of hemolysis.

### Defect found and corrected during this check

The file amr_batch_v4_shortpool.csv on the server (dated 2026-08-24 13:39) was
the **10-candidate single-run batch** written from short_len19_seed43, not the
19-candidate five-run merge. The batch was regenerated into
results/batches/tiered_merged.csv and the older CSV was never overwritten, so for
approximately one week the file named amr_batch_v4_shortpool.csv did not match
the methodology document, the deck, or the externally screened set.

Rebuilt 2026-09-02 by rebuild_v4_batch.py from tiered_merged.csv (19 rows) with
external predictor calls merged in; the old file is retained as
amr_batch_v4_shortpool_10cand_SUPERSEDED.csv.

A second defect surfaced in the same step: the first diversity check used
`awk -F, '{print ">"$1"\n"$2}'`, selecting columns by position. The superseded
CSV had a leading batch-label column, so the FASTA contained ID strings rather
than sequences. cd-hit discarded all 19 with warnings and reported "0 clusters —
program completed", which reads as success. **Select CSV columns by header name,
never by position.**

Seventh instance of the same class of defect in this project (--skip_ampep
producing a null column; the LanguageExpert monkeypatch; b2_metrics.json
overwritten by B3; six unused raw database files; New_AMP_positives/ never wired
in; CD-HIT -l default discarding short peptides; and this). The general rule:
**regenerating an artifact under a new name does not retire the old one, and an
artifact's existence never establishes what is inside it.**


---

## CORRECTION 2026-09-03 — ESM-2 cache truncation at 62 residues

### The defect

The frozen ESM-2 residue cache (`amplexus/data/esm2_residue_cache.pt`) stores at
most **62 residue positions per sequence**. Cache construction used a tokenizer
`max_length` of 64; stripping BOS/EOS leaves 62. `embed_sequences` returns a mask
of the truncated length, so nothing downstream errors — the C-terminus of every
longer sequence is simply absent from the model's input.

Detected by `scripts/gate2_forward_check.py`, which asserts
`mask.sum(1)[i] == len(seq)` and had been failing on a 92-residue sequence. The
script printed `mask sum per row: [6.0, 25.0, 62.0]  (should match seq lengths)`
immediately above the assertion. The check was correct; its failure was never
read. Ninth silent-artifact defect in this project.

### Exposure

    frozen cache            886 / 39,709 entries truncated (2.23%), mean 14.9
                            residues lost, max 38
    training positives      0 / 7,073 truncated (0.00%)
    training negatives      0 / 8,908 truncated (0.00%)
    Gabere matched          12 / 7,691 truncated (0.16%)
    Gabere novel            824 / 4,818 truncated (17.10%)
      novel positives       61.76% truncated, mean length 67.9
      novel negatives       15.13% truncated, mean length 45.4
    CPP924 clean            0 / 523 (max length 61) — UNAFFECTED

**B2's training was not affected.** No sequence in the training corpus exceeds
62 aa, so the model never trained on truncated input. This is an evaluation-side
correction only; no retraining is required.

The novel stratum carries a **46.6 pp class asymmetry** in truncation exposure
(positives 61.8%, negatives 15.1%). AUROC is a between-class ranking statistic,
so asymmetric information loss biases it directly.

### Correction procedure

`reembed_fulllength.py` re-embedded both Gabere strata at full length
(`max_length=1024`, assertion that residue count equals sequence length) into
standalone caches, merged with the frozen cache so full-length entries override
truncated ones. Frozen cache SHA-256 unchanged
(`fba84329b2116e647f131001ec36a286d861e52528fc0916ade564cd33a25630`).
Merged cache: `amplexus/data/esm2_merged_fulllen.pt`, 53,175 entries, 53 still
truncated (training-corpus sequences not in either stratum).

### Corrected results — these supersede all earlier Gabere figures

                              truncated (superseded)        full-length (CURRENT)
    Gabere full AUROC         0.8299                        0.8242
    matched AUROC             0.8535 [0.8352, 0.8715]       0.8544 [0.8361, 0.8719]
    novel AUROC               0.7432 [0.6984, 0.7836]       0.7120 [0.6644, 0.7565]
    matched - novel gap       0.1103                        0.1424
    d language, matched       -0.0550 [-0.0736, -0.0367]    -0.0558 [-0.0744, -0.0380]
    d language, novel         +0.0840 [+0.0385, +0.1320]    +0.1148 [+0.0653, +0.1661]
    d physio, matched         -0.0240 [-0.0314, -0.0175]    -0.0235 [-0.0308, -0.0168]
    d physio, novel           -0.0084 [-0.0154, -0.0009]    +0.0006 [-0.0065, +0.0084] ns

Matched moved 0.0009 — inside the ~0.002 MC-dropout noise floor, as expected
given only 12 of 7,691 matched sequences were truncated. This served as the
internal control on the procedure.

### Interpretation — the effect was SUPPRESSED by truncation, not created by it

Language-ablated novel AUROC is **0.8272 under both caches**, bit-identical,
because the three surviving experts read whole-sequence descriptors and never
consult the residue cache. The entire baseline change (0.7432 -> 0.7120) is
therefore attributable to LanguageExpert receiving more of each sequence and
doing more harm with it.

A length-restricted control (sequences <= 62 aa only, no truncation possible)
gives novel AUROC 0.8475 with d language -0.0253 [-0.0803, +0.0377], ns
(n_pos = 78). Combined with the full-length result, this indicates that **ESM-2's
harm on novel sequences scales with sequence length**: negligible on short
peptides, +0.1148 across the full stratum. This is a mechanistic refinement, not
a refutation — the sign flip is stronger after correction, not weaker.

Artifacts: `results/ablation_b2_ci_FULLLEN.json`,
`results/ablation_b2_ci_LE62.json`, `results/bootstrap_ci_b2_FULLLEN.json`,
`TRUNCATION_AUDIT.json`.

### Consequence for the pre-committed threshold

The pre-commit was: Gabere novel AUROC < 0.77 -> Path X (document as null
result). Under the superseded figures the point estimate was 0.7432 with a 95%
CI of [0.6984, 0.7836], which **contained** 0.77, so the correct statement was
that the decision was taken on the pre-specified point estimate and that failure
was not demonstrated.

Under the corrected figures the point estimate is 0.7120 with CI
[0.6644, **0.7565**], which **excludes** 0.77. The model is now demonstrably
below the pre-committed threshold, not merely below it on a point estimate.
Update this statement wherever it appears.

### Unaffected results

- All contamination-audit figures (1,260 Gabere and 399 CPP924 leaked positives,
  0 negatives). Measured by exact set intersection; truncation is irrelevant.
- The memorisation gap +0.0623 [+0.0430, +0.0822] and its per-expert
  localisation. Measured on the matched stratum against shared negatives; 0.16%
  truncation exposure.
- All CPP924 results (max sequence length 61).
- All internal test-set metrics and threshold calibration (training and internal
  splits contain no sequence over 62 aa).
- The v4 synthesis batch (16-20 aa).

### Open item

`scripts/build_residue_cache.py` still hardcodes the truncating `max_length`.
Any future cache build repeats the defect. Fix before B4 or any corpus rebuild,
and add the `gate2_forward_check.py` assertion to the pipeline as a gate rather
than a manual script.
