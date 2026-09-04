#!/usr/bin/env python3
"""
dedup90_l4.py — redo the 90% dedup with CD-HIT's short-sequence filter disabled.

ROOT CAUSE of the 1,125 missing sequences: cd-hit's -l flag ("length of
throw_away_sequences") defaults to 10, so every sequence of length <= 10 was
silently discarded before clustering. Confirmed by the length boundary: missing
max = 10, present min = 11. 930 of the 1,125 were dbaasp_mic32 — the
MIC-verified set is rich in short peptides.

This re-runs with -l 4 (floor at the corpus minimum of 5) and ASSERTS that
every input sequence appears in the cluster file. Evidence-tier negatives remain
exempt from dedup.

    python3 dedup90_l4.py
"""
import json, re, subprocess, sys
from pathlib import Path
import pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
IN   = BASE / "unified" / "amplexus_training_b3gen_noleak.csv"
WORK = BASE / "unified" / "_dedup"
OUT  = BASE / "unified" / "amplexus_training_b3gen_dedup90_final.csv"

EXEMPT = {"dbaasp_inactive_hardneg", "cpp_neg_tiered"}
PRIO   = {"dbaasp_inactive_hardneg": 3, "cpp_neg_tiered": 3,
          "dbaasp_mic32": 2, "amplexus_v1": 1}

WORK.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(IN).reset_index(drop=True)
df["sequence"] = df.sequence.astype(str).str.upper().str.strip()
df["_idx"] = df.index
N = len(df)
L = df.sequence.str.len()
print(f"corpus {N:,}   length {L.min()}–{L.max()}   "
      f"<=10aa: {int((L<=10).sum()):,}")

fa = WORK / "b3gen_l4.fa"
with open(fa, "w") as f:
    for i, s in zip(df._idx, df.sequence):
        f.write(f">s{i}\n{s}\n")

out = WORK / "b3gen_dedup90_l4.fa"
cmd = ["cd-hit", "-i", str(fa), "-o", str(out), "-c", "0.90", "-n", "5",
       "-l", "4", "-M", "16000", "-T", "16", "-d", "0"]
print("running: " + " ".join(cmd), flush=True)
try:
    subprocess.run(cmd, check=True, capture_output=True, text=True)
except subprocess.CalledProcessError as e:
    sys.exit(f"cd-hit failed:\n{e.stderr[-2000:]}")

clusters, cur = [], []
for line in open(str(out) + ".clstr"):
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
gap = set(range(N)) - seen
print(f"clusters {len(clusters):,}  covering {len(seen):,}/{N:,}")
if gap:
    g = df.loc[sorted(gap)]
    print(f"  STILL MISSING {len(gap):,}  lengths "
          f"{g.sequence.str.len().min()}–{g.sequence.str.len().max()}")
    sys.exit("cd-hit is still dropping sequences — lower -l further and re-run")
print("  full coverage confirmed")

keep = set()
for cl in clusters:
    sub = df.loc[cl]
    keep |= set(sub[sub.src.isin(EXEMPT)]._idx.astype(int))
    rest = sub[~sub.src.isin(EXEMPT)]
    if len(rest):
        rest = rest.copy()
        rest["_p"] = rest.src.map(PRIO).fillna(0)
        rest["_k"] = (rest[["amp", "cpp", "hemolytic"]] != -1).sum(axis=1)
        rest["_L"] = rest.sequence.str.len()
        keep.add(int(rest.sort_values(["_p", "_k", "_L"],
                                      ascending=False)._idx.iloc[0]))

res = df.loc[sorted(keep)].drop(columns=["_idx"]).reset_index(drop=True)
orig = pd.read_csv(IN).src.value_counts()
for s in EXEMPT:
    assert int((res.src == s).sum()) == int(orig.get(s, 0)), f"{s} exemption leaked"

rl = res.sequence.str.len()
print(f"\nfinal dedup90: {len(res):,}   (v1 18,099 · v3 19,383)")
print(f"  amp pos {int((res.amp==1).sum()):,}  neg {int((res.amp==0).sum()):,}  "
      f"ratio {(res.amp==1).sum()/max((res.amp==0).sum(),1):.2f}:1")
print(f"  cpp pos {int((res.cpp==1).sum()):,}  neg {int((res.cpp==0).sum()):,}")
print(f"  length: median {int(rl.median())}, "
      f"5-25aa {int(rl.between(5,25).sum()):,} ({100*rl.between(5,25).mean():.1f}%), "
      f"<=10aa {int((rl<=10).sum()):,}")
print("\nretention vs pre-dedup:")
for s, n in orig.items():
    k = int((res.src == s).sum())
    print(f"  {s:<26} {k:>6,} / {n:>6,}  ({100*k/n:5.1f}%)")

res.to_csv(OUT, index=False)
print(f"\nwrote {OUT}")
(BASE / "B3_DEDUP90_FINAL.json").write_text(json.dumps(
    {"corpus_in": N, "clusters": len(clusters), "out": len(res),
     "cdhit_l": 4, "short_seqs_recovered": int((L <= 10).sum()),
     "by_source": {k: int(v) for k, v in res.src.value_counts().items()}}, indent=2))
print(f"wrote {BASE/'B3_DEDUP90_FINAL.json'}")
print("\nNEXT: 40% clustering for the split — also with -l 4, and -n 2 for c=0.4.")
