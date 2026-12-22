# Data availability

## What is in this repository

- **Benchmark leak identifier lists** (`data/benchmark_leaks/`). The 1,260
  Gabere-Noble 2017 sequences and 57 label conflicts found in the training
  corpus. These are identifiers and sequences already public in the benchmark
  itself; publishing them lets any group decontaminate without re-running the
  audit.
- **The v4 synthesis batch** (`data/batch_v4/`), 19 generated peptides with all
  scores and external predictor calls.
- **All analysis code** and **all results JSON**.
- **Corpus construction report** (`corpus/merge_amp_pool_report.txt`) with
  per-database counts.

## What is NOT in this repository, and why

**Source database records.** The AMP positive corpus was assembled from
DRAMP 4.0 (antibacterial subset), DBAASP v3 and APD6 (natural). Each database
carries its own licence and none permit redistribution. Published here instead:
the retrieval and cleaning scripts, and the exact per-database counts
(23,161 input → 17,175 exact-unique → 8,567 after CD-HIT at 90% identity).
Reproduce by downloading each source under its own terms and running
`corpus/`, which holds every script in the pipeline, in order:
`parse_dbaasp.py`, `merge_amp_pool.py`, `merge_cppsite3.py`,
`download_uniprot_negatives.py`, `clean_negatives.py`, `parse_hemolytik2.py`,
`merge_hemolytic_sets.py`, `build_unified_dataset.py` and
`split_40pct_identity.py`.
(`parse_dbaasp.py` must run first: it writes `dbaasp_amp_sequences.fasta` for
the AMP pool and `dbaasp_hemolytic_labeled.csv`, which is the measured-HC50
source that `merge_hemolytic_sets.py` reads as its first input. Without it the
haemolysis classes cannot be rebuilt.)
(`clean_amp_positive_UNUSED.py` is retained under that name deliberately: it
belongs to a six-database pipeline that never trained the model of record.)

Verify your rebuild against `supplementary/S2_corpus_labels_and_splits/`, which carries
every row's label vector and a truncated SHA-256 of its sequence. Matching
hashes prove an identical corpus without any restricted record being
redistributed.

**ESM-2 embedding caches.** 2.8 GB (frozen) and 700 MB (overlay). Regenerate
with `scripts/extend_overlay_cache.py` against
`facebook/esm2_t33_650M_UR50D`; embeddings are deterministic given the model.

**Model checkpoints.** See `docs/model_of_record_decision.md`. Whether to
publish `best_model_b2.pt` is a separate decision — it is 3.2 MB and could be
released, but note that it was trained on a corpus that overlaps the benchmarks
used to evaluate it (quantified in `docs/RESULTS_FROZEN.md`), so any downstream
user must apply the same decontamination.

## Reproducing the contamination audit

The audit needs only the benchmarks and your own training corpus:

    python3 audit/diagnose_gabere_leak.py
    python3 audit/prepare_cpp924.py

Both report overlap counts and write decontaminated benchmark files. Neither
requires our corpus.

## Deliberate differences from the working tree

Two files in `eval/` differ from `~/AMP_peptide_testing_model/`:

- `eval/ablation_b2_ci.py` — stratum defaults point at the decontaminated
  files. The working-tree copy keeps the original defaults so that re-running it
  reproduces the numbers recorded in `docs/RESULTS_FROZEN.md` exactly, including
  the contaminated ones cited there for comparison.
- `eval/benchmark.py` — adds a per-task `THRESHOLDS` dict (hemolytic 0.140).
  The working-tree copy evaluates all heads at 0.5.

Neither change alters any published number. Both make the published scripts
produce the reported results by default rather than requiring command-line
overrides. Do not sync these two files between the trees.
