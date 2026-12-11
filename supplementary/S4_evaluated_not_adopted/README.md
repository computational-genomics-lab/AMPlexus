# Evaluated and not adopted

These datasets were evaluated for inclusion in the model of record and not
adopted. They are cited rather than redistributed.

| Dataset | Count | Where |
|---|---|---|
| MIC-graded DBAASP inactives (Upadhyay) | 335 | doi:10.5281/zenodo.21704606 |
| Evidence-tiered CPP negatives (Upadhyay) | 217 | doi:10.5281/zenodo.21704606 |
| Six-database AMP positive pipeline | 34,949 | not published; derived from restricted databases |

Reason for non-adoption: two retraining attempts (B3-v1, B3-v2) folded in the
MIC-graded set and both lost clean-Gabere novel AUROC (0.7432 -> 0.6498 and
0.6542). Of 7,126 MIC-graded positives, 6,974 (97.9%) are homologous at >= 40%
identity to existing training positives, leaving 152 new families.

OPEN AT TIME OF WRITING: 10 of the 217 CPP negatives were found present in the
training corpus (7 in train, 3 in test), 5 of them carrying the opposite label.
This must be resolved before the "not adopted" wording is final.
