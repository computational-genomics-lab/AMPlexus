#!/usr/bin/env python3
"""
redundancy_weight.py — keep every sequence; control redundancy by weight.

Deduplication at 90% deletes 3,078 sequences, 2,431 of them from the
MIC-verified DBAASP set. That deletion is not needed for leakage control: since
train/val/test assignment is by 40%-identity cluster, two sequences at 95%
identity are necessarily in the same 40% cluster and therefore in the same
partition. Near-duplicates cannot straddle the split.

The real cost of redundancy is family over-representation — DBAASP holds
hundreds of magainin analogs and one copy of an obscure AMP, so gradient weight
follows study effort rather than biology.

Inverse cluster-size weighting fixes that without deleting anything: a
40-member analog series contributes the same total weight as a singleton.

    redundancy_weight = 1 / (size of its 90%-identity cluster)
    final_weight      = sample_weight * redundancy_weight   [renormalised]

The training loop must honour `final_weight`. If it ignores sample weights, this
step does nothing — check before training.

    python3 redundancy_weight.py
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

BASE  = Path("~/AMP_peptide_testing_model").expanduser()
IN    = BASE / "unified" / "amplexus_training_b3gen_noleak.csv"
CLSTR = BASE / "unified" / "_dedup" / "b3gen_dedup90_l4.fa.clstr"
OUT   = BASE / "unified" / "amplexus_training_b3gen_weighted.csv"

df = pd.read_csv(IN).reset_index(drop=True)
df["sequence"] = df.sequence.astype(str).str.upper().str.strip()
N = len(df)
if "sample_weight" not in df.columns:
    df["sample_weight"] = 1.0

clusters, cur = [], []
for line in open(CLSTR):
    if line.startswith(">Cluster"):
        if cur:
            clusters.append(cur)
        cur = []
        continue
    for m in re.finditer(r">s(\d+)\b", line):
        cur.append(int(m.group(1)))
if cur:
    clusters.append(cur)

seen = {i for cl in clusters for i in cl}
assert seen == set(range(N)), f"{len(set(range(N))-seen)} sequences uncovered — " \
                              "re-run cd-hit with -l 4"
print(f"corpus {N:,}   clusters {len(clusters):,}   "
      f"(all sequences retained — nothing deleted)")

cid = np.empty(N, int); csize = np.empty(N, float)
for k, cl in enumerate(clusters):
    for i in cl:
        cid[i] = k; csize[i] = len(cl)
df["cluster90"] = cid
df["cluster90_size"] = csize.astype(int)
df["redundancy_weight"] = 1.0 / csize

sz = pd.Series(csize)
print(f"\ncluster sizes: median {int(sz.median())}, mean {sz.mean():.2f}, "
      f"max {int(sz.max())}")
print(f"  singletons {int((sz==1).sum()):,} ({100*(sz==1).mean():.1f}%)")
big = df.nlargest(5, "cluster90_size")[["cluster90_size", "src", "sequence"]]
print("\nlargest analog families:")
for _, r in big.iterrows():
    print(f"  n={r.cluster90_size:>3}  {r.src:<26} {r.sequence[:46]}")

df["final_weight"] = df.sample_weight * df.redundancy_weight
df["final_weight"] *= N / df.final_weight.sum()          # mean weight = 1.0

print("\neffective sample size by source (sum of final_weight):")
for s, g in df.groupby("src"):
    print(f"  {s:<26} n={len(g):>6,}  eff={g.final_weight.sum():>8.1f}  "
          f"mean_w={g.final_weight.mean():.3f}")

print(f"\nlabel balance (weighted):")
for task in ("amp", "cpp"):
    p = df.loc[df[task] == 1, "final_weight"].sum()
    n = df.loc[df[task] == 0, "final_weight"].sum()
    print(f"  {task}  pos {p:>8.1f}  neg {n:>8.1f}  ratio {p/max(n,1e-9):.2f}:1")

rl = df.sequence.str.len()
print(f"\nlength: median {int(rl.median())}, "
      f"5-25aa {int(rl.between(5,25).sum()):,} ({100*rl.between(5,25).mean():.1f}%)")

df.to_csv(OUT, index=False)
print(f"\nwrote {OUT}  ({len(df):,} rows, {len(df.columns)} cols)")
(BASE / "B3_WEIGHTING.json").write_text(json.dumps(
    {"n": N, "clusters": len(clusters),
     "singletons": int((sz == 1).sum()), "max_cluster": int(sz.max()),
     "effective_n_by_src": {k: float(v) for k, v in
                            df.groupby("src").final_weight.sum().items()}}, indent=2))
print(f"wrote {BASE/'B3_WEIGHTING.json'}")
print("\nBEFORE TRAINING: confirm the training loop uses `final_weight`.")
print("If it does not, this file is identical to no dedup at all and the")
print("heavily-studied families will dominate.")
print("\nNEXT: 40% clustering for the split (cd-hit -c 0.40 -n 2 -l 4).")
