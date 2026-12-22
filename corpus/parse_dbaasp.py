#!/usr/bin/env python3
"""
parse_dbaasp.py
===============
AMPlexus — DBAASP v3 Parser
Processes all 5 DBAASP segments into:
  1. dbaasp_amp_sequences.fasta     → feeds AMP+ pool
  2. dbaasp_hemolytic_labeled.csv   → feeds hemolytic head (HC50 labels)
  3. dbaasp_parse_report.txt        → audit log

Usage:
    cd ~/AMP_peptide_testing_model/AMP_positives/dbaasp/
    python3 parse_dbaasp.py

Author: AMPlexus pipeline
"""

import os
import re
import csv

# ── Config ────────────────────────────────────────────────────────────────────
MAIN_CSV_FILES = [
    "dbaasp_1.csv", "dbaasp_2.csv", "dbaasp_3.csv",
    "dbaasp_4.csv", "dbaasp_5.csv"
]
FASTA_FILES = [
    "dbaasp_1.txt", "dbaasp_2.txt", "dbaasp_3.txt",
    "dbaasp_4.txt", "dbaasp_5.txt"
]
HC_CSV_FILES = [
    "dbaasp_hc1.csv", "dbaasp_hc2.csv", "dbaasp_hc3.csv",
    "dbaasp_hc4.csv", "dbaasp_hc5.csv"
]

STANDARD_AA   = set('ACDEFGHIKLMNPQRSTVWY')
MIN_LEN       = 5
MAX_LEN       = 150
HC50_THRESHOLD = 100.0   # µM — below this = hemolytic

OUT_FASTA     = "dbaasp_amp_sequences.fasta"
OUT_HEMO_CSV  = "dbaasp_hemolytic_labeled.csv"
OUT_REPORT    = "dbaasp_parse_report.txt"

# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_sequence(raw_seq):
    """Remove spaces, tabs, digits; uppercase."""
    seq = re.sub(r'[\s\t\d]', '', raw_seq).upper()
    return seq


def is_standard(seq):
    return len(seq) >= MIN_LEN and len(seq) <= MAX_LEN and \
           all(c in STANDARD_AA for c in seq)


def extract_numeric_id(fasta_header):
    """
    Extract numeric ID from DBAASP FASTA headers.
    "> DBAASPS_10 ..." → "10"
    "> DBAASPR_11 ..." → "11"
    """
    match = re.search(r'DBAASP[SR]_(\d+)', fasta_header)
    return match.group(1) if match else None


def parse_hc50(activity_measure, concentration, unit):
    """
    Parse HC50 from DBAASP HC columns.
    Returns (hc50_value_uM, label) where label is 0/1/-1.

    Cases handled:
      - "HC50"        → use concentration directly
      - "% Hemolysis" → single-point; use heuristic (>50% at ≤100µM = 1)
      - "MHC"         → minimum hemolytic concentration, treat like HC50
      - anything else → -1 (unknown)
    """
    try:
        conc = float(str(concentration).strip())
    except (ValueError, TypeError):
        return None, -1

    # Normalise to µM
    unit = str(unit).strip().lower()
    if unit in ('nm', 'nmol/l', 'nmol/ml'):
        conc_um = conc / 1000.0
    elif unit in ('mm', 'mmol/l'):
        conc_um = conc * 1000.0
    elif unit in ('µg/ml', 'ug/ml', 'mg/l'):
        conc_um = conc          # approximate (avg AMP MW ~2500 Da → 1µg/ml ≈ 0.4µM)
        # keep as-is; threshold still ~100 is conservative
    else:
        conc_um = conc          # assume µM

    act = str(activity_measure).strip().lower()

    if 'hc50' in act or 'mhc' in act:
        label = 1 if conc_um < HC50_THRESHOLD else 0
        return conc_um, label

    elif '% hemolysis' in act or '%hemolysis' in act or 'percent' in act:
        # Single-point: >50% hemolysis at ≤100 µM → call hemolytic
        pct_match = re.search(r'([\d.]+)\s*%', str(activity_measure))
        if pct_match:
            pct = float(pct_match.group(1))
            if pct >= 50 and conc_um <= HC50_THRESHOLD:
                return conc_um, 1
            elif pct < 10:
                return conc_um, 0
        return conc_um, -1     # ambiguous single-point

    return conc_um, -1


# ── Step 1: Parse FASTA files → {id: sequence} ───────────────────────────────

def parse_fasta_files(files):
    """Parse DBAASP .txt FASTA files. Returns {numeric_id: sequence}."""
    id_to_seq = {}
    skipped   = {'non_std': 0, 'multimer_space': 0, 'no_id': 0}

    for fname in files:
        if not os.path.exists(fname):
            print(f"  ⚠️  Not found: {fname}")
            continue

        header, seq_parts = None, []
        with open(fname, encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if header is not None:
                        raw_seq = ''.join(seq_parts)
                        num_id  = extract_numeric_id(header)
                        seq     = clean_sequence(raw_seq)
                        if num_id is None:
                            skipped['no_id'] += 1
                        elif ' ' in raw_seq.strip() or raw_seq.count(' ') > 2:
                            skipped['multimer_space'] += 1
                        elif is_standard(seq):
                            id_to_seq[num_id] = seq
                        else:
                            skipped['non_std'] += 1
                    header    = line
                    seq_parts = []
                else:
                    seq_parts.append(line)

        # Last record
        if header is not None:
            raw_seq = ''.join(seq_parts)
            num_id  = extract_numeric_id(header)
            seq     = clean_sequence(raw_seq)
            if num_id and is_standard(seq):
                id_to_seq[num_id] = seq

    return id_to_seq, skipped


# ── Step 2: Parse HC CSV files → [{id, hc50, label, ...}] ────────────────────

def parse_hc_files(files):
    """Parse DBAASP hemolytic CSV files. Returns list of dicts."""
    records = []
    skipped = 0

    for fname in files:
        if not os.path.exists(fname):
            print(f"  ⚠️  Not found: {fname}")
            continue

        with open(fname, encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid  = str(row.get('Peptide ID', '')).strip().strip('"')
                seq  = clean_sequence(row.get('Peptide Sequence', ''))
                cell = str(row.get('Target Cell', '')).strip()
                act  = str(row.get('Activity Measure for Lysis', '')).strip()
                conc = str(row.get('Peptide Concentration', '')).strip()
                unit = str(row.get('Unit', '')).strip()

                # Only use human erythrocyte / RBC data for hemolysis label
                cell_lower = cell.lower()
                is_rbc = any(x in cell_lower for x in [
                    'erythrocyte', 'rbc', 'red blood', 'human blood',
                    'sheep blood', 'sheep erythrocyte', 'horse blood'
                ])

                if not is_rbc:
                    skipped += 1
                    continue

                hc50_um, label = parse_hc50(act, conc, unit)

                records.append({
                    'peptide_id': pid,
                    'sequence':   seq,
                    'target_cell': cell,
                    'activity':   act,
                    'hc50_uM':    hc50_um,
                    'hemolytic':  label,    # 1=hemolytic, 0=non-hemo, -1=unknown
                    'amp':        1,
                    'cpp':        -1,
                })

    return records, skipped


# ── Step 3: Main ──────────────────────────────────────────────────────────────

def main():
    report_lines = []

    def log(msg):
        print(msg)
        report_lines.append(msg)

    log("=" * 60)
    log("  AMPlexus — DBAASP v3 Parser")
    log("=" * 60)

    # ── Parse FASTA ───────────────────────────────────────────────
    log("\n── 1. Parsing FASTA/TXT files ───────────────────────────")
    id_to_seq, fasta_skip = parse_fasta_files(FASTA_FILES)
    log(f"   Sequences parsed        : {len(id_to_seq):,}")
    log(f"   Skipped non-standard    : {fasta_skip['non_std']:,}")
    log(f"   Skipped multimers       : {fasta_skip['multimer_space']:,}")
    log(f"   Skipped no ID           : {fasta_skip['no_id']:,}")

    # ── Parse HC CSVs ─────────────────────────────────────────────
    log("\n── 2. Parsing HC (hemolytic) CSV files ──────────────────")
    hc_records, hc_skip_nonrbc = parse_hc_files(HC_CSV_FILES)
    log(f"   HC entries (RBC only)   : {len(hc_records):,}")
    log(f"   Skipped non-RBC cells   : {hc_skip_nonrbc:,}")

    # Label distribution
    label_counts = {1: 0, 0: 0, -1: 0}
    for r in hc_records:
        label_counts[r['hemolytic']] += 1
    log(f"   Hemolytic (1)           : {label_counts[1]:,}")
    log(f"   Non-hemolytic (0)       : {label_counts[0]:,}")
    log(f"   Ambiguous (-1)          : {label_counts[-1]:,}")

    # ── Write AMP+ FASTA ──────────────────────────────────────────
    log("\n── 3. Writing AMP+ FASTA ────────────────────────────────")
    with open(OUT_FASTA, 'w') as f:
        for num_id, seq in id_to_seq.items():
            f.write(f">DBAASP_{num_id} source=dbaasp amp=1\n")
            for i in range(0, len(seq), 60):
                f.write(seq[i:i+60] + '\n')

    with open(OUT_FASTA) as f:
        written = sum(1 for l in f if l.startswith('>'))
    log(f"   Written to {OUT_FASTA}")
    log(f"   Sequences written       : {written:,}")

    # ── Write hemolytic labeled CSV ───────────────────────────────
    log("\n── 4. Writing hemolytic labeled CSV ─────────────────────")
    fieldnames = ['peptide_id','sequence','amp','cpp','hemolytic',
                  'hc50_uM','target_cell','activity']

    with open(OUT_HEMO_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames,
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(hc_records)

    log(f"   Written to {OUT_HEMO_CSV}")
    log(f"   Rows written            : {len(hc_records):,}")

    # ── Length distribution ───────────────────────────────────────
    log("\n── 5. Length distribution of AMP+ sequences ─────────────")
    lengths = [len(s) for s in id_to_seq.values()]
    buckets = {'5-10':0,'11-20':0,'21-30':0,'31-50':0,'51-100':0,'101-150':0}
    for l in lengths:
        if   l <= 10:  buckets['5-10']    += 1
        elif l <= 20:  buckets['11-20']   += 1
        elif l <= 30:  buckets['21-30']   += 1
        elif l <= 50:  buckets['31-50']   += 1
        elif l <= 100: buckets['51-100']  += 1
        else:          buckets['101-150'] += 1
    max_v = max(buckets.values()) or 1
    for label, count in buckets.items():
        bar = '█' * int(count / max_v * 35)
        log(f"   {label:>9} aa │{bar:<35}│ {count:>5}")

    log(f"\n   Mean length             : {sum(lengths)/len(lengths):.1f} aa")
    log(f"   Length range            : {min(lengths)}–{max(lengths)} aa")

    # ── Summary ───────────────────────────────────────────────────
    log("\n── 6. Output summary ────────────────────────────────────")
    log(f"   {OUT_FASTA:<40} → merge into AMP+ pool")
    log(f"   {OUT_HEMO_CSV:<40} → hemolytic head training")
    log(f"   {OUT_REPORT:<40} → this report")
    log("\n── 7. Next step ─────────────────────────────────────────")
    log("   Merge into AMP+ pool:")
    log("   cat ../processed/dramp_amp_positives_raw.fasta \\")
    log("       ../apd6_natural.fasta \\")
    log(f"       {OUT_FASTA} \\")
    log("       > ../processed/all_amp_positives_raw.fasta")
    log("   Then run CD-HIT 90% on all_amp_positives_raw.fasta")
    log("=" * 60)

    # Save report
    with open(OUT_REPORT, 'w') as f:
        f.write('\n'.join(report_lines))
    print(f"\n📄 Report saved → {OUT_REPORT}")


if __name__ == "__main__":
    main()
