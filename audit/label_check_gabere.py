#!/usr/bin/env python3
"""
label_check_gabere.py — how are the leaked sequences distributed across
Gabere's positive and negative classes?

803 exact training members is a footnote if they are spread evenly and a table
rewrite if they are concentrated in the positive class. This answers that.

Read-only. Run from ~/AMP_peptide_testing_model/.
    python3 label_check_gabere.py
"""

import json, re
from collections import Counter
from pathlib import Path
import pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
P_GAB   = BASE / "test_sets" / "gabere_noble_2017.fasta"
P_TRAIN = BASE / "unified" / "train.csv"
P_VAL   = BASE / "unified" / "val.csv"
P_TEST  = BASE / "unified" / "test.csv"
P_UNI   = BASE / "unified" / "amplexus_training_unified.csv"


def read_fasta(path):
    out, hdr, cur = {}, None, []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if hdr is not None and cur:
                out.setdefault("".join(cur).upper(), hdr)
            hdr, cur = line[1:].strip(), []
        elif line.strip():
            cur.append(line.strip())
    if hdr is not None and cur:
        out.setdefault("".join(cur).upper(), hdr)
    return out


def seqset(p):
    if not p.exists():
        return set()
    d = pd.read_csv(p)
    c = next((x for x in ("sequence", "seq", "Sequence") if x in d.columns), None)
    return set(d[c].astype(str).str.upper().str.strip()) if c else set()


gab = read_fasta(P_GAB)
print(f"Gabere sequences: {len(gab):,}\n")

# ---- 1. show what the headers actually look like -------------------------
hdrs = list(gab.values())
print("--- 12 sample headers ---")
for h in hdrs[:6] + hdrs[-6:]:
    print("  " + h[:110])

# tokenise headers to find the field that varies as a label
toks = Counter()
for h in hdrs:
    for t in re.split(r"[|_\s:/,;.-]+", h):
        if t and not t.isdigit() and len(t) < 25:
            toks[t.lower()] += 1
print("\n--- 25 most common header tokens ---")
for t, n in toks.most_common(25):
    print(f"  {t:<28} {n:>7,}  ({100*n/len(gab):5.1f}%)")

# ---- 2. infer the label -------------------------------------------------
POS = re.compile(r"\b(pos|positive|amp|antimicrobial|true|active|1)\b", re.I)
NEG = re.compile(r"\b(neg|negative|non[-_]?amp|nonamp|decoy|false|inactive|0)\b", re.I)

label = {}
for s, h in gab.items():
    n, p = bool(NEG.search(h)), bool(POS.search(h))
    label[s] = 0 if (n and not p) else (1 if (p and not n) else None)

cnt = Counter(label.values())
print(f"\ninferred labels -> pos {cnt.get(1,0):,} | neg {cnt.get(0,0):,} | "
      f"UNRESOLVED {cnt.get(None,0):,}")
if cnt.get(None, 0) > 0.05 * len(gab):
    print("  !! label inference is unreliable. Read the sample headers above and\n"
          "     tell me the actual convention; do not trust the table below.")

# ---- 3. cross with the leak --------------------------------------------
train, val, test = seqset(P_TRAIN), seqset(P_VAL), seqset(P_TEST)
uni = seqset(P_UNI)

rep, rows = {}, []
for name, s in (("train.csv", train), ("val.csv", val), ("test.csv", test),
                ("unified(all)", uni)):
    inter = s & set(gab)
    c = Counter(label[x] for x in inter)
    rows.append((name, len(inter), c.get(1, 0), c.get(0, 0), c.get(None, 0)))
    rep[name] = {"overlap": len(inter), "gab_pos": c.get(1, 0),
                 "gab_neg": c.get(0, 0), "unresolved": c.get(None, 0)}

print(f"\n{'split':<16}{'∩Gab':>8}{'Gab pos':>10}{'Gab neg':>10}{'?':>7}"
      f"{'% of Gab pos':>14}{'% of Gab neg':>14}")
print("-" * 79)
npos, nneg = cnt.get(1, 0) or 1, cnt.get(0, 0) or 1
for name, n, p, ng, u in rows:
    print(f"{name:<16}{n:>8,}{p:>10,}{ng:>10,}{u:>7,}"
          f"{100*p/npos:>13.2f}%{100*ng/nneg:>13.2f}%")

# ---- 4. the label conflicts --------------------------------------------
if P_UNI.exists():
    d = pd.read_csv(P_UNI)
    d["sequence"] = d.sequence.astype(str).str.upper().str.strip()
    d = d[d.sequence.isin(gab)]
    conf = d[(d.amp == 0) & (d.sequence.map(lambda x: label.get(x) == 1))]
    print(f"\nHARD LABEL CONFLICTS (amp=0 in training, positive in Gabere): "
          f"{len(conf):,}")
    rep["hard_label_conflicts"] = len(conf)
    if len(conf):
        (BASE / "test_sets" / "gabere_label_conflicts.txt").write_text(
            "\n".join(sorted(conf.sequence)))
        print("  -> test_sets/gabere_label_conflicts.txt")

rep["gabere_total"] = len(gab)
rep["gabere_pos"] = cnt.get(1, 0)
rep["gabere_neg"] = cnt.get(0, 0)
(BASE / "GABERE_LABEL_AUDIT.json").write_text(json.dumps(rep, indent=2))
print(f"\nwrote {BASE/'GABERE_LABEL_AUDIT.json'}")
