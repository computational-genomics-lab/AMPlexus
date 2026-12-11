# Synthetic hard negatives — provisional

`synthetic_hard_negatives.csv` holds 429 rows, derived by subtracting the UniProt
negative set from the `amp=0` class of the training table.

The project record for 2026-06-10 states that **427** constructed sequences were
added: single-amino-acid runs, dipeptide repeats, and real antimicrobial
peptides with their residues shuffled. The two-row discrepancy is most likely
UniProt sequences that were dropped from `uniprot_negatives_final.csv` but
retained in the corpus, which would make the subtraction slightly wrong rather
than the count.

This file is provisional until the discrepancy is resolved by inspection. Do
not cite a count from it yet.
