"""
merge_hemolytic_sets.py
────────────────────────────────────────────────────────────────────────────
Combines all hemolytic training sources into a single deduplicated CSV:

  Source 1: DBAASP v3          (dbaasp_hemolytic_labeled.csv)  ← already have
  Source 2: HemoPI-1 main      (hemopi1_main_pos/neg.fa)       ← already have
  Source 3: HemoPI-2 main      (hemopi2_main_pos/neg.fa)       ← already have
  Source 4: HemoPI-3 main      (hemopi3_main_pos/neg.fa)       ← already have
  Source 5: Hemolytik 2.0      (hemolytik2_labeled.csv)        ← just parsed

Output: hemolytic_all_merged.csv  →  columns: sequence, hemolytic, source
Then runs CD-HIT at 90% identity → hemolytic_dedup90.csv

Usage:
    python3 merge_hemolytic_sets.py

Edit the PATHS dict at the top to match your directory layout.
"""

import csv
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


# ── EDIT THESE PATHS if your layout differs ──────────────────────────────────

BASE = Path.home() / "AMP_peptide_testing_model" / "Hemolytic"

PATHS = {
    # DBAASP labeled CSV (from your earlier parsing step)
    "dbaasp": Path.home() / "AMP_peptide_testing_model" / "AMP_positives" / "dbaasp" / "dbaasp_hemolytic_labeled.csv",

    # HemoPI FASTA files
    "hemopi1_pos": BASE / "hemopi" / "hemopi1_main_pos.fa",
    "hemopi1_neg": BASE / "hemopi" / "hemopi1_main_neg.fa",
    "hemopi2_pos": BASE / "hemopi" / "hemopi2_main_pos.fa",
    "hemopi2_neg": BASE / "hemopi" / "hemopi2_main_neg.fa",
    "hemopi3_pos": BASE / "hemopi" / "hemopi3_main_pos.fa",
    "hemopi3_neg": BASE / "hemopi" / "hemopi3_main_neg.fa",

    # Hemolytik 2.0 parsed output
    "hemolytik2": BASE / "hemolytik" / "hemolytik2_labeled.csv",

    # Output files
    "merged":     BASE / "hemolytic_all_merged.csv",
    "merged_fa":  BASE / "hemolytic_merged.fasta",      # for CD-HIT
    "dedup_fa":   BASE / "hemolytic_dedup90",           # CD-HIT prefix
    "final_csv":  BASE / "hemolytic_dedup90.csv",       # final output
}

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


# ── helpers ──────────────────────────────────────────────────────────────────

def is_standard(seq: str) -> bool:
    return bool(seq) and all(c in STANDARD_AA for c in seq.upper())


def read_fasta(path: Path):
    """Yield (header, sequence) from a FASTA file."""
    header, seq = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq).upper()
                header, seq = line[1:], []
            else:
                seq.append(line)
    if header is not None:
        yield header, "".join(seq).upper()


def load_labeled_csv(path: Path, source_name: str):
    """Load a CSV with columns: sequence, hemolytic, source"""
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq = row["sequence"].strip().upper()
            if not is_standard(seq) or not (5 <= len(seq) <= 100):
                continue
            try:
                label = int(row["hemolytic"])
            except ValueError:
                continue
            records.append({
                "sequence":  seq,
                "hemolytic": label,
                "source":    row.get("source", source_name),
            })
    return records


def load_hemopi_fasta(pos_path: Path, neg_path: Path, name: str):
    """Load HemoPI positive and negative FASTA files."""
    records = []
    for path, label in [(pos_path, 1), (neg_path, 0)]:
        if not path.exists():
            print(f"  WARNING: {path} not found — skipping")
            continue
        for _, seq in read_fasta(path):
            seq = seq.upper()
            if not is_standard(seq) or not (5 <= len(seq) <= 100):
                continue
            records.append({
                "sequence":  seq,
                "hemolytic": label,
                "source":    f"{name}_{'pos' if label==1 else 'neg'}",
            })
    return records


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    all_records = []
    stats = Counter()

    # ── Load each source ─────────────────────────────────────────────────────

    print("Loading sources...")

    # 1. DBAASP
    if PATHS["dbaasp"].exists():
        recs = load_labeled_csv(PATHS["dbaasp"], "DBAASP_v3")
        all_records.extend(recs)
        stats["DBAASP"] += len(recs)
        print(f"  DBAASP v3          : {len(recs):6d} records")
    else:
        print(f"  DBAASP: NOT FOUND at {PATHS['dbaasp']}")

    # 2. HemoPI 1/2/3
    for i in [1, 2, 3]:
        recs = load_hemopi_fasta(
            PATHS[f"hemopi{i}_pos"],
            PATHS[f"hemopi{i}_neg"],
            f"HemoPI{i}"
        )
        all_records.extend(recs)
        stats[f"HemoPI{i}"] += len(recs)
        print(f"  HemoPI-{i}           : {len(recs):6d} records")

    # 3. Hemolytik 2.0
    if PATHS["hemolytik2"].exists():
        recs = load_labeled_csv(PATHS["hemolytik2"], "Hemolytik2")
        all_records.extend(recs)
        stats["Hemolytik2"] += len(recs)
        print(f"  Hemolytik 2.0      : {len(recs):6d} records")
    else:
        print(f"  Hemolytik2: NOT FOUND at {PATHS['hemolytik2']}")

    print(f"\n  Total before dedup : {len(all_records):6d} records")

    # ── Exact sequence deduplication (keep first, prefer label=1) ────────────
    seen = {}
    for r in all_records:
        seq = r["sequence"]
        if seq not in seen:
            seen[seq] = r
        elif r["hemolytic"] == 1 and seen[seq]["hemolytic"] == 0:
            # Hemolytic label wins over non-hemolytic when conflict
            seen[seq] = r

    deduped = list(seen.values())
    print(f"  After exact dedup  : {len(deduped):6d} records")

    # ── Write merged CSV ─────────────────────────────────────────────────────
    PATHS["merged"].parent.mkdir(parents=True, exist_ok=True)
    with open(PATHS["merged"], "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "hemolytic", "source"])
        writer.writeheader()
        writer.writerows(deduped)

    # ── Write FASTA for CD-HIT ───────────────────────────────────────────────
    with open(PATHS["merged_fa"], "w") as f:
        for i, r in enumerate(deduped):
            f.write(f">{i}|hemo={r['hemolytic']}|{r['source']}\n{r['sequence']}\n")

    # ── Run CD-HIT at 90% identity ───────────────────────────────────────────
    print("\nRunning CD-HIT at 90% identity...")
    cdhit_cmd = [
        "cd-hit",
        "-i", str(PATHS["merged_fa"]),
        "-o", str(PATHS["dedup_fa"]),
        "-c", "0.90",
        "-n", "5",
        "-M", "4000",
        "-T", "4",
        "-d", "0",
    ]
    result = subprocess.run(cdhit_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  CD-HIT error: {result.stderr[-300:]}")
        print("  Saving exact-dedup CSV as final output instead.")
        import shutil
        shutil.copy(PATHS["merged"], PATHS["final_csv"])
    else:
        # Parse CD-HIT FASTA output back to CSV
        final_records = []
        cdhit_fa = Path(str(PATHS["dedup_fa"]))
        for header, seq in read_fasta(cdhit_fa):
            # Header format: idx|hemo=0or1|source
            m = re.search(r"hemo=(\d)\|(.+)", header)
            if m:
                final_records.append({
                    "sequence":  seq.upper(),
                    "hemolytic": int(m.group(1)),
                    "source":    m.group(2),
                })

        with open(PATHS["final_csv"], "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["sequence", "hemolytic", "source"])
            writer.writeheader()
            writer.writerows(final_records)

        print(f"  After CD-HIT 90%   : {len(final_records):6d} records")

        label_counts = Counter(r["hemolytic"] for r in final_records)
        print(f"\n{'='*55}")
        print("  FINAL HEMOLYTIC TRAINING SET")
        print(f"{'='*55}")
        print(f"  Total sequences    : {len(final_records)}")
        print(f"    Hemolytic  (1)   : {label_counts[1]}")
        print(f"    Non-hemo   (0)   : {label_counts[0]}")
        print(f"  Output             : {PATHS['final_csv']}")
        print(f"{'='*55}")


if __name__ == "__main__":
    main()
