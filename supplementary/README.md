# AMPlexus — supplementary data

| Folder | Contents |
|---|---|
| `S1_data_we_created/` | The UniProt negative set (CC-BY 4.0), the 429 synthetic hard negatives with their construction type, and the generated candidate batches. |
| `S2_corpus_labels_and_splits/` | The 18,913-row corpus and its 13,478 / 2,643 / 2,792 split as row ids, label vectors, sequence lengths and a 16-character SHA-256 of each sequence. |
| `S3_audits/` | Benchmark contamination and label audits, truncation audit, threshold calibration, specificity and envelope-discrimination results, artifact manifest. |
| `S4_evaluated_not_adopted/` | Datasets evaluated and not used, cited by DOI. |
| `S5_code/` | The complete pipeline: corpus construction, splitting, benchmark exclusion, training, evaluation and candidate generation. |

Every file is listed with its SHA-256 in `MANIFEST_sha256.tsv`.

## Why sequences are withheld from S2

The training corpus is assembled from DRAMP 4.0, DBAASP v3, APD6, CPPsite 3.0,
HemoPI and Hemolytik 2.0. None of those permits redistribution, and a DOI does
not change that. Publishing the label vectors with a hash of each sequence lets
anyone rebuild the corpus from the sources under their own terms and prove the
result is identical, without a restricted record being redistributed here.

    python3 S5_code/parse_dbaasp.py
    python3 S5_code/merge_amp_pool.py
    python3 S5_code/merge_cppsite3.py
    python3 S5_code/download_uniprot_negatives.py && python3 S5_code/clean_negatives.py
    python3 S5_code/parse_hemolytik2.py && python3 S5_code/merge_hemolytic_sets.py
    python3 S5_code/build_unified_dataset.py
    python3 S5_code/exclude_benchmarks.py
    python3 S5_code/split_40pct_identity.py

`parse_dbaasp.py` must run first: `merge_amp_pool.py` needs the FASTA it writes,
and `merge_hemolytic_sets.py` reads its `dbaasp_hemolytic_labeled.csv` as the
measured-HC50 source for both haemolysis classes.

Then hash your sequences and compare against `S2_corpus_labels_and_splits/`.

## Corpus of record

18,913 rows. `amp` 7,073 / 8,908 / 2,932 masked. `cpp` 1,084 / 8,909 / 8,920
masked. `hemolytic` 453 / 10,769 / 7,691 masked. Split 13,478 / 2,643 / 2,792 by
40%-identity cluster, 71.3 / 14.0 / 14.8%.

Two earlier builds exist and are superseded: a 17,777-row build (split
12,533 / 2,618 / 2,626) and a 21,239-row build that was never used. The model of
record trained on the 18,913-row build; its residue cache holds 18,913 sequences.

## Known limitations, stated

- Every negative class is annotation-derived. The haemolysis negative class is
  10,769 of which 1,509 (14.0%) appear in the curated haemolysis table; the
  remainder are untested UniProt sequences carrying `hemolytic=0`.
- 56 members of the AMP positive class and 5 of the CPP positive class carry a
  measured value contradicting their annotation (S4).
- **The haemolysis labels are mostly not HC50-derived.** Of the 2,221 rows in
  `hemolytic_dedup90.csv`, only **16 carry an explicit numeric HC50**. The rest
  are 910 DBAASP v3 records, 751 HemoPI sequences and 544 Hemolytik 2.0 records.
  Membership in that table therefore means *assayed in some form*, not
  *HC50 measured*, and the 1,509 figure above should be read that way.
- The labelling rules, as implemented, are not a single HC50 threshold:
  - `parse_dbaasp.py` routes 6,046 of 6,569 rows through a **single-point
    percent-haemolysis heuristic** — `>= 50%` haemolysis at a concentration
    `<= 100 µM` is positive, `< 10%` is negative, anything else is masked `-1`.
    Only 10 rows reach its HC50/MHC branch, which uses a strict `< 100 µM`.
    Note the inclusive `<=` in the percent branch: 114 rows at exactly
    100.0 µM are labelled positive.
  - `parse_hemolytik2.py` uses a strict `< 100 µM`, and coerces a record stated
    as `HC50 > 100 µM` to exactly 100.0, so part of the negative class carries a
    lower bound rather than a measurement.
  - The `hc50_uM` column in `dbaasp_hemolytic_labeled.csv` is a misnomer: for
    the percent-haemolysis rows it holds the assay concentration, not an HC50.
  `hemolytic_dedup90.csv` retains only sequence, label and source, so none of
  this is recoverable from the published file — rerun both parsers.
- The internal benchmark used MC dropout without a seed until 2026-12-13;
  AMP AUROC is 0.9549 +/- 0.0002 (mean +/- SD, n=7, 50 passes).
