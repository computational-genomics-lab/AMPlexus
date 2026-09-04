"""
stratify_val.py — split val_v3.csv into val_matched and val_novel
by cd-hit-2d at 40% identity against train_v3.csv.

A val sequence is 'matched' if it has a train neighbor at >=40% identity,
'novel' if it does not. Matches the Gabere-Noble stratification methodology.
"""
import subprocess, os
from pathlib import Path
import pandas as pd
from Bio import SeqIO

ROOT = Path.home() / "AMP_peptide_testing_model"
UNIFIED = ROOT / "unified"
OUT = ROOT / "unified"
WORK = ROOT / "unified" / "_strat_work"
WORK.mkdir(exist_ok=True)

train_csv = UNIFIED / "train_v3.csv"
val_csv = UNIFIED / "val_v3.csv"

print(f"Loading train from {train_csv}")
train_df = pd.read_csv(train_csv)
print(f"  {len(train_df):,} train sequences")

print(f"Loading val from {val_csv}")
val_df = pd.read_csv(val_csv)
print(f"  {len(val_df):,} val sequences")

# Write FASTA files for cd-hit-2d
train_fa = WORK / "train.fasta"
val_fa = WORK / "val.fasta"

with open(train_fa, "w") as fh:
    for i, seq in enumerate(train_df["sequence"]):
        fh.write(f">tr_{i}\n{seq}\n")
with open(val_fa, "w") as fh:
    for i, seq in enumerate(val_df["sequence"]):
        fh.write(f">val_{i}\n{seq}\n")

# cd-hit-2d: cluster val (db2) against train (db1) at 40% identity
# -n 2 required for c < 0.5
out_fa = WORK / "val_vs_train_40pct.fasta"
print("\nRunning cd-hit-2d at 40% identity...")
subprocess.run([
    "cd-hit-2d",
    "-i", str(train_fa),
    "-i2", str(val_fa),
    "-o", str(out_fa),
    "-c", "0.40",
    "-n", "2",
    "-M", "8000",
    "-T", "4",
    "-d", "0",
], check=True)

# Sequences in the output FASTA are val seqs with NO train match -> novel.
# Sequences NOT in the output are val seqs that matched train -> matched.
novel_ids = {rec.id for rec in SeqIO.parse(out_fa, "fasta")}
print(f"\ncd-hit-2d wrote {len(novel_ids):,} novel (no train neighbor at 40%)")
print(f"Implied matched: {len(val_df) - len(novel_ids):,}")

# Tag each val row with its bucket
val_df = val_df.reset_index(drop=True)
val_df["row_id"] = [f"val_{i}" for i in range(len(val_df))]
val_df["stratum"] = val_df["row_id"].apply(
    lambda x: "novel" if x in novel_ids else "matched"
)

# Sanity: verify counts
n_novel = (val_df["stratum"] == "novel").sum()
n_matched = (val_df["stratum"] == "matched").sum()
assert n_novel + n_matched == len(val_df), "stratum count mismatch"

# AMP positive distribution per stratum (you'll want this for the paper)
print("\nStratum breakdown:")
print(val_df.groupby("stratum").agg(
    n=("sequence", "count"),
    amp_pos=("amp", lambda s: (s == 1).sum()),
    amp_neg=("amp", lambda s: (s == 0).sum()),
))

# Save: full val with stratum column, plus separate files for convenience
val_df.drop(columns=["row_id"]).to_csv(OUT / "val_v3_stratified.csv", index=False)
val_df[val_df["stratum"] == "novel"].drop(columns=["row_id", "stratum"]).to_csv(
    OUT / "val_v3_novel.csv", index=False
)
val_df[val_df["stratum"] == "matched"].drop(columns=["row_id", "stratum"]).to_csv(
    OUT / "val_v3_matched.csv", index=False
)

print(f"\n✓ Wrote {OUT}/val_v3_stratified.csv (full + stratum column)")
print(f"✓ Wrote {OUT}/val_v3_novel.csv      ({n_novel:,} rows)")
print(f"✓ Wrote {OUT}/val_v3_matched.csv    ({n_matched:,} rows)")
print(f"\nNext: the B2 training loop reads val_v3_novel.csv for the kill criterion.")
