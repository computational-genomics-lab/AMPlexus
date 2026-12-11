# Supplementary data

Numbering follows the dataset table in the manuscript.

- **S1_redistributable/** — data we created or that carries a permissive licence:
  the UniProt negative set (CC-BY 4.0), the 427 synthetic hard negatives, and the
  generated candidate batches.
- **S2_labels_and_splits/** — the corpus and its train/validation/test partition as
  row ids, label vectors and a truncated SHA-256 of each sequence. Sequences are
  withheld because the source databases do not permit redistribution; the hash lets
  you verify that a corpus you rebuild with `corpus/` is identical to ours.
- **S3_audits/** — benchmark contamination audits, leak and label-conflict lists,
  truncation audit, artifact manifest.
- **S4_evaluated_not_adopted/** — pointers and DOIs for datasets evaluated and not used.
- **S5_restricted/** — present only if a source database's licence was confirmed to
  permit redistribution.

Every file is listed with its SHA-256 in `MANIFEST_sha256.tsv`.

## Rebuilding the corpus

    python3 corpus/merge_amp_pool.py
    python3 corpus/merge_cppsite3.py
    python3 corpus/download_uniprot_negatives.py && python3 corpus/clean_negatives.py
    python3 corpus/build_unified_dataset.py
    python3 audit/exclude_benchmarks.py
    python3 corpus/split_40pct_identity.py

Then compare your sequence hashes against `S2_labels_and_splits/`.
