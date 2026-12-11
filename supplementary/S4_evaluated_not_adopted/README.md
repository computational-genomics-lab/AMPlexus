# Evaluated and not adopted

These datasets were evaluated for inclusion in the model of record. They are
cited rather than redistributed, because they are already public.

| Dataset | Count | Where |
|---|---|---|
| MIC-graded DBAASP inactives (Upadhyay) | 335 | doi:10.5281/zenodo.21704606 |
| Evidence-tiered CPP negatives (Upadhyay) | 217 | doi:10.5281/zenodo.21704606 |
| Six-database AMP positive pipeline | 34,949 | not published; derived from restricted databases |

## Why they were not adopted for training

Two retraining attempts (B3-v1, B3-v2) folded in the MIC-graded set and both
lost clean-Gabere novel AUROC: 0.7432 for B2 against 0.6498 and 0.6542. The
cause is coverage, not label quality. Of 7,126 MIC-graded positives, 1,975
(27.7%) are exact duplicates of existing training positives and 6,974 (97.9%)
are homologous at >= 40% identity, leaving 152 genuinely new families (2.1%).
Adding all 7,126 moved only 11 sequences out of the Gabere novel stratum.

The MIC grading is a real improvement in evidence quality — `MIC <= 32 ug/mL
measured in >= 3 species` rather than `a database says this is an AMP` — but
not an improvement in coverage, and novel-stratum generalisation is a coverage
problem.

## Overlap with the training corpus — measured 2026-12-11

The phrase "not adopted" describes the curation decision. It does **not** mean
the sequences are absent from the corpus, and a set intersection shows they are
not absent:

| Deposit | In the corpus | train / val / test | Carrying the opposite label |
|---|---|---|---|
| 335 MIC-graded inactives | 83 | 57 / 11 / 15 | **56 labelled `amp=1`** |
| 217 CPP negatives | 10 | 7 / 0 / 3 | **5 labelled `cpp=1`** |

Ninety-three rows in total, sixty-one hard label conflicts, eighteen of them in
the test split. Peptides with a measured MIC of 256 ug/mL or above across three
or more species appear in the training table labelled antimicrobial. This is a
defect in the positive class, not only an overlap.

It also bears on the specificity and envelope-discrimination analyses, whose
premise is that the 335 sit outside training. Any statistic computed over the
full 335 mixes held-out with trained material. Those analyses should be reported
over the 252 members that are genuinely outside the corpus.

The 61 conflicting sequences are listed in `../S3_audits/` once the audit is
re-run, and in the project record at
`AMPLEXUS_TRUE_DATASETS_*/07_CONTAMINATION_aditya_deposit_in_corpus.csv`.
