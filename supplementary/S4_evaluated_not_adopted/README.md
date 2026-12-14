# Evaluated and not adopted

Cited, not redistributed; both deposits are already public.

| Dataset | n | DOI |
|---|---|---|
| MIC-graded DBAASP inactives (Upadhyay) | 335 | 10.5281/zenodo.21704606 |
| Evidence-tiered CPP negatives (Upadhyay) | 217 | 10.5281/zenodo.21704606 |
| Six-database AMP positive pipeline | 34,949 | not published; derived from restricted databases |

## Why not adopted

Two retraining runs (B3-v1, B3-v2) folded in the MIC-graded set and both lost
clean-Gabere novel AUROC: 0.7432 for the model of record against 0.6498 and
0.6542. The cause is coverage, not label quality. Of 7,126 MIC-graded positives,
6,974 (97.9%) have a >= 40% identity homolog already in the training set,
leaving 152 new families. Adding all 7,126 moved 11 sequences out of the
novel benchmark stratum.

In the published pipeline these deposits are read by exactly one script,
`corpus/build_b3gen_dataset.py`, where they enter the rejected B3 corpus as
weighted hard negatives. No code on the model-of-record track reads them.

## Overlap with the training corpus

"Not adopted" describes the curation decision, not sequence disjointness:

| Deposit | In the corpus | train / val / test | Carrying the opposite label |
|---|---|---|---|
| 335 MIC-graded inactives | 83 | 57 / 11 / 15 | 56 labelled `amp=1` |
| 217 CPP negatives | 10 | 7 / 0 / 3 | 5 labelled `cpp=1` |

Both pipelines drew independently on DBAASP v3, which supplies 38.9% of the
positive input, so the same peptides were selected twice on different evidence.
The 61 label conflicts are reported in the manuscript as a measured bound on
annotation quality in the positive classes, not as contamination. Removing the
18 affected test rows changes internal AMP AUROC from 0.9549 to 0.9547, within
the benchmark's run-to-run variance (SD 1.8e-4, n=7).
