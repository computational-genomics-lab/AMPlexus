#!/usr/bin/env python3
"""
split_b3.py — train/val/test split for B3, cluster-aware and stratified.

DESIGN
  1. Splits are assigned by 90%-IDENTITY CLUSTER, not by sequence. Near-
     duplicates therefore cannot straddle train and val — the leakage that
     inflates matched-stratum metrics.
  2. val and test are then stratified into MATCHED (>=40% identity to some
     training sequence) and NOVEL (<40%) via cd-hit-2d. Matched is supposed to
     contain homologs; that is the point of the stratum. What it must not
     contain is near-identical copies, which (1) prevents.
  3. Cluster assignment is stratified on a joint label key so AMP/CPP/hemolytic
     balance is preserved across splits.

Writes B3-prefixed files. B2's train_v3.csv / val_v3*.csv are NOT touched.

    python3 split_b3.py
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
IN   = BASE / "unified" / "amplexus_training_b3gen_weighted.csv"
WORK = BASE / "unified" / "_split_b3"
SEED, FRAC = 42, (0.70, 0.15, 0.15)

rng = np.random.default_rng(SEED)
WORK.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(IN)
df["sequence"] = df.sequence.astype(str).str.upper().str.strip()
assert "cluster90" in df.columns, "run redundancy_weight.py first"
assert "final_weight" in df.columns, "no final_weight column"
print(f"corpus {len(df):,}   clusters {df.cluster90.nunique():,}")

# ---- stratify clusters on their dominant label signature ------------------
def sig(g):
    return (int(g.amp.max()), int(g.cpp.max()), int(g.hemolytic.max()))
cl = df.groupby("cluster90").apply(
    lambda g: pd.Series({"n": len(g), "sig": str(sig(g))})).reset_index()
print(f"label signatures: {cl.sig.nunique()}")

train_c, val_c, test_c = set(), set(), set()
for s, grp in cl.groupby("sig"):
    ids = grp.cluster90.to_numpy()
    rng.shuffle(ids)
    n = len(ids)
    a = int(round(FRAC[0]*n)); b = a + int(round(FRAC[1]*n))
    train_c |= set(ids[:a]); val_c |= set(ids[a:b]); test_c |= set(ids[b:])

part = pd.Series("test", index=df.index)
part[df.cluster90.isin(train_c)] = "train"
part[df.cluster90.isin(val_c)]   = "val"
df["split"] = part.values

assert not (train_c & val_c) and not (train_c & test_c) and not (val_c & test_c), \
    "cluster assigned to more than one split"

for sp in ("train", "val", "test"):
    g = df[df.split == sp]
    print(f"\n{sp:<6} n={len(g):>6,}  clusters={g.cluster90.nunique():>6,}  "
          f"eff_n={g.final_weight.sum():>8.1f}")
    for t in ("amp", "cpp", "hemolytic"):
        p, n = int((g[t] == 1).sum()), int((g[t] == 0).sum())
        print(f"    {t:<10} pos {p:>6,}  neg {n:>6,}  "
              f"prev {100*p/max(p+n,1):>5.2f}%")

# ---- 40% stratification of val and test against train --------------------
def fasta(seqs, p):
    with open(p, "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">q{i}\n{s}\n")

def read_fa(p):
    out, cur = set(), []
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            if cur: out.add("".join(cur)); cur = []
        elif line: cur.append(line.upper())
    if cur: out.add("".join(cur))
    return out

tr_seqs = df.loc[df.split == "train", "sequence"].tolist()
fasta(tr_seqs, WORK/"train.fa")

strata = {}
for sp in ("val", "test"):
    q = df.loc[df.split == sp, "sequence"].tolist()
    fasta(q, WORK/f"{sp}.fa")
    out = WORK/f"{sp}_novel.fa"
    cmd = ["cd-hit-2d", "-i", str(WORK/"train.fa"), "-i2", str(WORK/f"{sp}.fa"),
           "-o", str(out), "-c", "0.40", "-n", "2", "-l", "4",
           "-M", "16000", "-T", "16", "-d", "0"]
    print(f"\n[{sp}] " + " ".join(cmd[:8]) + " ...", flush=True)
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        sys.exit(f"cd-hit-2d failed:\n{e.stderr[-1500:]}")
    novel = read_fa(out)
    miss = set(q) - novel - {s for s in q if s not in novel}
    lab = np.where(df.loc[df.split == sp, "sequence"].isin(novel),
                   "novel", "matched")
    df.loc[df.split == sp, "stratum"] = lab
    nm, nn = int((lab == "matched").sum()), int((lab == "novel").sum())
    strata[sp] = {"matched": nm, "novel": nn}
    print(f"  matched {nm:,}  novel {nn:,}  "
          f"({100*nn/max(nm+nn,1):.1f}% novel)")
    for st in ("matched", "novel"):
        sub = df[(df.split == sp) & (df.stratum == st)]
        p = int((sub.amp == 1).sum()); n = int((sub.amp == 0).sum())
        print(f"    {st:<8} amp pos {p:>5,} neg {n:>5,}")
        if p < 30:
            print(f"      !! only {p} AMP positives — AUROC on this stratum "
                  "will have a very wide CI")

# ---- write ----------------------------------------------------------------
U = BASE/"unified"
files = {}
for sp in ("train", "val", "test"):
    g = df[df.split == sp].drop(columns=["split"])
    p = U/f"b3_{sp}.csv"; g.to_csv(p, index=False); files[sp] = len(g)
for st in ("matched", "novel"):
    g = df[(df.split == "val") & (df.stratum == st)].drop(columns=["split"])
    p = U/f"b3_val_{st}.csv"; g.to_csv(p, index=False); files[f"val_{st}"] = len(g)
print("\nwrote:")
for k, v in files.items():
    print(f"  unified/b3_{k}.csv   {v:,}")

(BASE/"B3_SPLIT.json").write_text(json.dumps(
    {"seed": SEED, "fractions": FRAC, "n": len(df),
     "counts": files, "strata": strata}, indent=2))
print(f"wrote {BASE/'B3_SPLIT.json'}")
print("\nNEXT: point scripts/gate5_b2_train.py lines ~69-72 at these files:")
print("  train_df       -> unified/b3_train.csv")
print("  val_full_df    -> unified/b3_val.csv")
print("  val_novel_df   -> unified/b3_val_novel.csv")
print("  val_matched_df -> unified/b3_val_matched.csv")
print("Do NOT overwrite train_v3.csv or val_v3*.csv.")
