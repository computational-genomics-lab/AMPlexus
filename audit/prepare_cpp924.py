#!/usr/bin/env python3
"""
prepare_cpp924.py — convert the PractiCPP CPP924 deposit into a benchmark CSV,
with the two traps handled explicitly.

TRAP 1 — inverted labels. The FASTA header is `>N|0` for CPP POSITIVES and
`>N|1` for non-CPPs. Taking |1 as positive gives AUROC ~0.03 and looks like a
catastrophic model failure rather than a parsing error. Verified by composition:
the |0 class is 18.5% Arg with mean net charge +5.24; the |1 class is 4.4% Arg
at -0.15.

TRAP 2 — non-canonical residues. B (Asn/Asp) and X appear in the deposit. Both
are dropped; ESM-2 tolerates X but your cache and physicochemical descriptors
assume the canonical 20.

Also runs the leak check that this whole exercise taught us to run first: your
CPP positives came from CPPsite 1-3 and CellPPD, and so did CPP924's.

    python3 prepare_cpp924.py
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
SRC  = BASE / "test_sets" / "CPP924.txt"
OUT  = BASE / "test_sets" / "cpp924.csv"
OUT_CLEAN = BASE / "test_sets" / "cpp924_clean.csv"
VALID = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

if not SRC.exists():
    sys.exit(f"put the deposit at {SRC} first")

rows, hdr = [], None
for line in open(SRC):
    line = line.strip()
    if line.startswith(">"):
        hdr = line[1:]
    elif line and hdr is not None:
        rows.append({"id": hdr.split("|")[0],
                     "raw_flag": int(hdr.split("|")[1]),
                     "sequence": line.upper()})
d = pd.DataFrame(rows)
print(f"parsed {len(d):,}  flag0={int((d.raw_flag==0).sum())}  "
      f"flag1={int((d.raw_flag==1).sum())}")

# ---- polarity, asserted not assumed --------------------------------------
argfrac = lambda g: np.mean([s.count("R") / len(s) for s in g.sequence])
a0, a1 = argfrac(d[d.raw_flag == 0]), argfrac(d[d.raw_flag == 1])
print(f"Arg fraction: flag0={100*a0:.1f}%  flag1={100*a1:.1f}%")
assert a0 > a1 * 2, ("polarity check FAILED — the |0 class is not the "
                     "arginine-rich CPP class. Inspect before proceeding.")
d["cpp"] = (d.raw_flag == 0).astype(int)      # flag 0 -> CPP positive
print(f"-> cpp=1: {int(d.cpp.sum())}   cpp=0: {int((d.cpp==0).sum())}")

# ---- non-canonical --------------------------------------------------------
bad = ~d.sequence.str.match(VALID)
print(f"\nnon-canonical residues in {int(bad.sum())} sequences: "
      f"{sorted(set(''.join(d.loc[bad,'sequence'])) - set('ACDEFGHIKLMNPQRSTVWY'))}")
print(f"  dropped by class: {d.loc[bad,'cpp'].value_counts().to_dict()}")
d = d[~bad].reset_index(drop=True)
d = d.drop_duplicates(subset="sequence").reset_index(drop=True)
print(f"retained {len(d):,}  (cpp=1: {int(d.cpp.sum())}, cpp=0: {int((d.cpp==0).sum())})")

lens = d.groupby("cpp").sequence.apply(lambda s: s.str.len().mean())
print(f"mean length by class: {lens.round(2).to_dict()}  "
      "(length-matched by design — no length shortcut, unlike the internal split)")

# ---- leak check against the training corpus ------------------------------
print("\n--- leak check ---")
found = False
for name in ("train.csv", "val.csv", "test.csv", "amplexus_training_unified.csv"):
    p = BASE / "unified" / name
    if not p.exists():
        continue
    t = pd.read_csv(p)
    c = next((x for x in ("sequence", "seq") if x in t.columns), None)
    if not c:
        continue
    s = set(t[c].astype(str).str.upper().str.strip())
    inter = s & set(d.sequence)
    sub = d[d.sequence.isin(inter)]
    flag = "  <-- TRAIN CONTAMINATION" if "train" in name and inter else ""
    print(f"  {name:<34} n={len(s):>7,}  overlap={len(inter):>4}  "
          f"(cpp+ {int(sub.cpp.sum())} / cpp- {int((sub.cpp==0).sum())}){flag}")
    if "train" in name and inter:
        found = True

leaked = set()
for name in ("train.csv", "val.csv", "test.csv"):
    p = BASE / "unified" / name
    if p.exists():
        t = pd.read_csv(p)
        c = next((x for x in ("sequence", "seq") if x in t.columns), None)
        if c:
            leaked |= set(t[c].astype(str).str.upper().str.strip()) & set(d.sequence)

d[["sequence", "cpp"]].to_csv(OUT, index=False)
clean = d[~d.sequence.isin(leaked)]
clean[["sequence", "cpp"]].to_csv(OUT_CLEAN, index=False)
print(f"\nwrote {OUT}        ({len(d):,})")
print(f"wrote {OUT_CLEAN}  ({len(clean):,}, {len(leaked)} leaked removed; "
      f"cpp+ {int(clean.cpp.sum())} / cpp- {int((clean.cpp==0).sum())})")
if found:
    print("\nReport the CLEAN number. Report both if the gap is material — "
          "same treatment as Gabere.")
print("\nNEXT: python3 benchmark.py --checkpoint "
      "amplexus/checkpoints/best_model_b2.pt --cpp924 test_sets/cpp924_clean.csv")
