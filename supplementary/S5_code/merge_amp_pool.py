#!/usr/bin/env python3
"""
merge_amp_pool.py
=================
AMPlexus — Tier 1 AMP+ Pool Merger
Merges DRAMP 4.0 + APD6 + DBAASP v3 into one raw FASTA,
then runs CD-HIT 90% to produce the final deduplicated AMP+ pool.

Usage:
    cd ~/AMP_peptide_testing_model/AMP_positives/
    python3 merge_amp_pool.py

Inputs  (relative to AMP_positives/):
    processed/dramp_amp_positives_raw.fasta
    apd6/apd6_natural.fasta
    dbaasp/dbaasp_amp_sequences.fasta

Outputs:
    processed/all_amp_positives_raw.fasta        (merged, exact-deduped)
    processed/all_amp_positives_dedup90.fasta     (CD-HIT 90% final pool)
    processed/merge_amp_pool_report.txt           (audit log)
"""

import os
import re
import subprocess
import sys

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_FILES = {
    "DRAMP 4.0" : "processed/dramp_amp_positives_raw.fasta",
    "APD6"      : "apd6/apd6_natural.fasta",
    "DBAASP v3" : "dbaasp/dbaasp_amp_sequences.fasta",
}

RAW_OUT     = "processed/all_amp_positives_raw.fasta"
DEDUP_OUT   = "processed/all_amp_positives_dedup90.fasta"
REPORT_OUT  = "processed/merge_amp_pool_report.txt"

STANDARD_AA  = set('ACDEFGHIKLMNPQRSTVWY')
CDHIT_ID     = 0.90
CDHIT_WORD   = 5
CDHIT_MEM    = 4000
CDHIT_THREAD = 4

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_fasta(path):
    """Return list of (header, sequence) tuples."""
    records = []
    header, seq_parts = None, []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if header is not None:
                    records.append((header, ''.join(seq_parts).upper()))
                header    = line[1:]
                seq_parts = []
            else:
                seq_parts.append(re.sub(r'[\s\t]', '', line))
    if header is not None:
        records.append((header, ''.join(seq_parts).upper()))
    return records


def is_valid(seq):
    return (len(seq) >= 5 and len(seq) <= 150 and
            all(c in STANDARD_AA for c in seq))


def write_fasta(records, path):
    with open(path, 'w') as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for i in range(0, len(seq), 60):
                f.write(seq[i:i+60] + '\n')


def count_seqs(path):
    with open(path) as f:
        return sum(1 for l in f if l.startswith('>'))


def length_stats(seqs):
    lengths = [len(s) for s in seqs]
    buckets = {
        '5–10'  : 0, '11–20' : 0, '21–30': 0,
        '31–50' : 0, '51–100': 0, '101–150': 0
    }
    for l in lengths:
        if   l <= 10:  buckets['5–10']    += 1
        elif l <= 20:  buckets['11–20']   += 1
        elif l <= 30:  buckets['21–30']   += 1
        elif l <= 50:  buckets['31–50']   += 1
        elif l <= 100: buckets['51–100']  += 1
        else:          buckets['101–150'] += 1
    return lengths, buckets


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    report = []

    def log(msg=''):
        print(msg)
        report.append(msg)

    log("=" * 60)
    log("  AMPlexus — Tier 1 AMP+ Pool Merger")
    log("=" * 60)

    # ── Check all input files exist ───────────────────────────────
    log("\n── 1. Input file check ──────────────────────────────────")
    for source, path in INPUT_FILES.items():
        if not os.path.exists(path):
            log(f"   ❌  Missing: {path}")
            log(f"       Expected source: {source}")
            sys.exit(1)
        n = count_seqs(path)
        log(f"   ✅  {source:<12} : {n:>7,} sequences  ({path})")

    # ── Parse and merge ───────────────────────────────────────────
    log("\n── 2. Parsing and merging ───────────────────────────────")
    all_records = []
    source_counts = {}

    for source, path in INPUT_FILES.items():
        records  = parse_fasta(path)
        valid    = [(h, s) for h, s in records if is_valid(s)]
        invalid  = len(records) - len(valid)
        all_records.extend([(h, s, source) for h, s in valid])
        source_counts[source] = len(valid)
        log(f"   {source:<12} : {len(valid):>6,} valid  "
            f"({invalid:>4} filtered — non-std AA / length)")

    log(f"\n   Total before exact dedup : {len(all_records):,}")

    # ── Exact deduplication (keep first occurrence) ───────────────
    log("\n── 3. Exact sequence deduplication ──────────────────────")
    seen     = {}
    dup_info = {'DRAMP 4.0': 0, 'APD6': 0, 'DBAASP v3': 0}

    for header, seq, source in all_records:
        if seq not in seen:
            seen[seq] = (header, source)
        else:
            dup_info[source] = dup_info.get(source, 0) + 1

    exact_deduped = [(h, s) for s, (h, _) in seen.items()]
    log(f"   Unique sequences         : {len(exact_deduped):,}")
    log(f"   Exact duplicates removed : {len(all_records) - len(exact_deduped):,}")
    for src, cnt in dup_info.items():
        log(f"     {src:<14}: {cnt:,} dupes absorbed")

    # ── Write merged raw FASTA ────────────────────────────────────
    log(f"\n── 4. Writing merged FASTA → {RAW_OUT} ──")
    os.makedirs("processed", exist_ok=True)
    write_fasta(exact_deduped, RAW_OUT)
    log(f"   Written : {count_seqs(RAW_OUT):,} sequences")

    # ── Run CD-HIT ────────────────────────────────────────────────
    log(f"\n── 5. Running CD-HIT at {int(CDHIT_ID*100)}% identity ──────────────────")
    cdhit_cmd = [
        "cd-hit",
        "-i", RAW_OUT,
        "-o", DEDUP_OUT,
        "-c", str(CDHIT_ID),
        "-n", str(CDHIT_WORD),
        "-M", str(CDHIT_MEM),
        "-T", str(CDHIT_THREAD),
        "-d", "0"
    ]
    log(f"   Command : {' '.join(cdhit_cmd)}")
    log("")

    result = subprocess.run(cdhit_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log(f"   ❌  CD-HIT failed:")
        log(result.stderr[-500:])
        log("   Install with: sudo apt install cd-hit")
        sys.exit(1)

    # ── Final stats ───────────────────────────────────────────────
    log(f"\n── 6. Final AMP+ pool stats ─────────────────────────────")
    before = count_seqs(RAW_OUT)
    after  = count_seqs(DEDUP_OUT)
    removed = before - after
    pct_kept = 100 * after / before if before else 0

    log(f"   Before CD-HIT  : {before:,}")
    log(f"   After CD-HIT   : {after:,}")
    log(f"   Removed        : {removed:,}  ({100-pct_kept:.1f}% near-duplicates)")
    log(f"   Kept           : {pct_kept:.1f}%")

    # Length distribution
    final_records = parse_fasta(DEDUP_OUT)
    final_seqs    = [s for _, s in final_records]
    lengths, buckets = length_stats(final_seqs)
    max_v = max(buckets.values()) or 1

    log(f"\n   Mean length    : {sum(lengths)/len(lengths):.1f} aa")
    log(f"   Length range   : {min(lengths)}–{max(lengths)} aa")
    log("")
    for label, count in buckets.items():
        bar = '█' * int(count / max_v * 35)
        log(f"   {label:>9} aa │{bar:<35}│ {count:>5}")

    # ── Summary ───────────────────────────────────────────────────
    log(f"\n── 7. Output files ──────────────────────────────────────")
    log(f"   {RAW_OUT}")
    log(f"     → merged raw pool ({before:,} sequences)")
    log(f"   {DEDUP_OUT}")
    log(f"     → FINAL AMP+ training input ({after:,} sequences)  ✅")
    log(f"\n── 8. Next steps ────────────────────────────────────────")
    log(f"   AMP+ head input  : {DEDUP_OUT}  ✅ DONE")
    log(f"   Hemolytic set    : combine dbaasp_hemolytic_labeled.csv")
    log(f"                      + Hemolytik 2.0 + HemoPI  ← NEXT")
    log(f"   CPP set          : CPPsite 3.0               ← NEXT")
    log(f"   Negatives        : UniProt SwissProt          ← NEXT")
    log("=" * 60)

    # Save report
    with open(REPORT_OUT, 'w') as f:
        f.write('\n'.join(report))
    print(f"\n📄 Report saved → {REPORT_OUT}")


if __name__ == "__main__":
    main()
