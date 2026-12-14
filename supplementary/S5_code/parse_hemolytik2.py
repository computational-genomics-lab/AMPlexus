"""
parse_hemolytik2.py
────────────────────────────────────────────────────────────────────────────
Parses Hemolytik 2.0 complete CSV and extracts labeled hemolysis records
for AMPlexus training.

Labeling logic (applied in priority order):
  1. non_hem == 'Non-hemolytic'     → label 0  (experimentally verified safe)
  2. non_hem == 'Low hemolytic'     → label 0  (< ~10% hemolysis)
  3. activity has HC50/LC50/HD50 with µM value < 100  → label 1 (hemolytic)
  4. activity has HC50/LC50/HD50 with µM value >= 100 → label 0
  5. all other rows                 → SKIPPED  (no quantitative label)

Non-standard AA filter: sequences containing chars outside the 20 canonical
amino acids are skipped (they are modified/cyclic peptides that need SMILES
encoding — AMPlexus handles those via the ChemExpert branch, not sequence).

Usage:
    python3 parse_hemolytik2.py \
        --csv  Hemolytik2_complete_data.csv \
        --out  hemolytik2_labeled.csv

Output columns:
    sequence, hemolytic (0/1), source
"""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


# ── helpers ──────────────────────────────────────────────────────────────────

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def is_standard(seq: str) -> bool:
    return bool(seq) and all(c in STANDARD_AA for c in seq.upper())


def parse_numeric_uM(text: str):
    """
    Extract the first numeric µM value from an activity string.
    Returns float or None if not found.
    Examples handled:
        'LC50 = 1.4±0.2 µM'  → 1.4
        'HC50 > 100 µM'       → 100.0
        'HD50 ~50 µM'         → 50.0
    """
    m = re.search(r"[><=~]?\s*([\d.]+)\s*(?:±[\d.]+)?\s*µM", text, re.I)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Parse Hemolytik 2.0 CSV")
    parser.add_argument("--csv",  default="Hemolytik2_complete_data.csv",
                        help="Input CSV file")
    parser.add_argument("--out",  default="hemolytik2_labeled.csv",
                        help="Output labeled CSV")
    parser.add_argument("--min_len", type=int, default=5,
                        help="Minimum sequence length (default 5)")
    parser.add_argument("--max_len", type=int, default=100,
                        help="Maximum sequence length (default 100)")
    args = parser.parse_args()

    records = []
    stats = Counter()

    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq = row["seq"].strip().upper()
            nh  = row["non_hem"].strip()
            act = row["activity"].strip()

            # ── filters ──────────────────────────────────────────────────────
            if not is_standard(seq):
                stats["skipped_nonstandard_AA"] += 1
                continue
            if not (args.min_len <= len(seq) <= args.max_len):
                stats["skipped_length"] += 1
                continue

            # ── labeling ─────────────────────────────────────────────────────
            label  = None
            source = ""

            if nh == "Non-hemolytic":
                label  = 0
                source = "non_hem_label"

            elif nh == "Low hemolytic":
                label  = 0
                source = "low_hemo_label"

            elif re.search(r"HC50|LC50|HD50", act, re.I):
                val = parse_numeric_uM(act)
                if val is not None:
                    label  = 1 if val < 100 else 0
                    source = f"HC50={val:.1f}uM"
                else:
                    stats["skipped_no_uM_value"] += 1
                    continue
            else:
                stats["skipped_no_label"] += 1
                continue

            records.append({
                "sequence":  seq,
                "hemolytic": label,
                "source":    f"Hemolytik2_{source}",
            })
            stats[f"label_{label}"] += 1

    # ── write output ─────────────────────────────────────────────────────────
    out_path = Path(args.out)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "hemolytic", "source"])
        writer.writeheader()
        writer.writerows(records)

    # ── report ───────────────────────────────────────────────────────────────
    print("=" * 55)
    print("  Hemolytik 2.0 Parser — Summary")
    print("=" * 55)
    print(f"  Total rows in CSV          : {sum(stats.values()) + len(records)}")
    print(f"  Skipped (non-standard AA)  : {stats['skipped_nonstandard_AA']}")
    print(f"  Skipped (length filter)    : {stats['skipped_length']}")
    print(f"  Skipped (no µM value)      : {stats['skipped_no_uM_value']}")
    print(f"  Skipped (no label)         : {stats['skipped_no_label']}")
    print(f"  ─────────────────────────────────")
    print(f"  Labeled records            : {len(records)}")
    print(f"    Hemolytic  (label=1)     : {stats['label_1']}")
    print(f"    Non-hemo   (label=0)     : {stats['label_0']}")
    print(f"  Output file                : {out_path}")
    print("=" * 55)


if __name__ == "__main__":
    main()
