#!/usr/bin/env python3
"""
diagnose_gabere_leak.py — attribute the 1,261 exact Gabere matches.

The only question that matters right now: were those sequences in B2's TRAIN
split? If yes, B2's Gabere full and matched AUROCs are partly memorisation, and
the matched-stratum LanguageExpert claim is not safe as written.

Run from ~/AMP_peptide_testing_model/ with `conda activate amplexus`:

    python3 diagnose_gabere_leak.py

Writes:
    GABERE_LEAK_AUDIT.json
    test_sets/gabere_leaked_exact.txt      the 1,261 sequences
    test_sets/gabere_clean.fasta           Gabere minus every training member
Nothing else is touched. B2 and RESULTS_FROZEN.md are read-only here.
"""

import json, glob, re
from pathlib import Path
import pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
P_GABERE = BASE / "test_sets" / "gabere_noble_2017.fasta"
P_ADITYA = BASE / "aditya_18826" / "ADITYA_amp_pos_mic32_full.csv"
P_UNIFIED_OLD = BASE / "unified" / "amplexus_training_unified.csv"


def read_fasta(path):
    if not Path(path).exists():
        return {}
    out, hdr, cur = {}, None, []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if hdr is not None and cur:
                out["".join(cur).upper()] = hdr
            hdr, cur = line[1:], []
        elif line:
            cur.append(line)
    if hdr is not None and cur:
        out["".join(cur).upper()] = hdr
    return out


def seqcol(df):
    for c in ("sequence", "seq", "Sequence", "peptide"):
        if c in df.columns:
            return c
    return None


rep = {}
gab = read_fasta(P_GABERE)                      # seq -> header
gseqs = set(gab)
print(f"Gabere sequences: {len(gseqs):,}")

# ---------------------------------------------------------------- sources
sources = {}

if P_UNIFIED_OLD.exists():
    old = pd.read_csv(P_UNIFIED_OLD)
    old["sequence"] = old.sequence.astype(str).str.upper().str.strip()
    sources["amplexus_v1_unified"] = set(old.sequence)

if P_ADITYA.exists():
    ad = pd.read_csv(P_ADITYA)
    sources["dbaasp_mic32"] = set(ad.sequence.astype(str).str.upper().str.strip())

# every plausible split file
split_files = sorted(
    set(glob.glob(str(BASE / "unified" / "*split*")) +
        glob.glob(str(BASE / "unified" / "*train*")) +
        glob.glob(str(BASE / "unified" / "*val*")) +
        glob.glob(str(BASE / "unified" / "*test*")) +
        glob.glob(str(BASE / "amplexus" / "data" / "*train*")) +
        glob.glob(str(BASE / "amplexus" / "data" / "*split*")) +
        glob.glob(str(BASE / "data" / "*train*")) +
        glob.glob(str(BASE / "data" / "*split*")))
)
print(f"\ncandidate split files found: {len(split_files)}")
for f in split_files:
    p = Path(f)
    if p.suffix.lower() not in (".csv", ".tsv", ".fasta", ".fa"):
        continue
    try:
        if p.suffix.lower() in (".fasta", ".fa"):
            s = set(read_fasta(p))
        else:
            d = pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",")
            c = seqcol(d)
            if c is None:
                continue
            s = set(d[c].astype(str).str.upper().str.strip())
            # if there's a split column, break it out
            for sc in ("split", "partition", "fold", "set"):
                if sc in d.columns:
                    for lvl, sub in d.groupby(sc):
                        sources[f"{p.name}::{sc}={lvl}"] = set(
                            sub[c].astype(str).str.upper().str.strip())
                    break
        sources[p.name] = s
    except Exception as e:
        print(f"  [skip] {p.name}: {e}")

# frozen ESM-2 cache — indirect evidence a sequence was embedded for training
cache = BASE / "amplexus" / "data" / "esm2_residue_cache.pt"
if cache.exists():
    try:
        import torch
        keys = torch.load(cache, map_location="cpu")
        if isinstance(keys, dict):
            sources["esm2_frozen_cache"] = {str(k).upper() for k in keys.keys()}
    except Exception as e:
        print(f"  [skip] frozen cache: {e}")

# ---------------------------------------------------------------- report
print(f"\n{'source':<48} {'n':>8} {'∩Gabere':>9} {'% of Gab':>9}")
print("-" * 78)
rep["sources"] = {}
for name, s in sources.items():
    inter = s & gseqs
    rep["sources"][name] = {"n": len(s), "gabere_overlap": len(inter),
                            "pct_of_gabere": round(100 * len(inter) / len(gseqs), 2)}
    flag = "  <-- TRAIN CONTAMINATION" if ("train" in name.lower() and inter) else ""
    print(f"{name[:48]:<48} {len(s):>8,} {len(inter):>9,} "
          f"{100*len(inter)/len(gseqs):>8.2f}%{flag}")

# ---------------------------------------------------------------- labels
all_train = set().union(*[s for n, s in sources.items()
                          if "cache" not in n and "test" not in n.lower()]) if sources else set()
leak = all_train & gseqs
print(f"\nUnion of all non-test sources ∩ Gabere : {len(leak):,} "
      f"({100*len(leak)/len(gseqs):.2f}% of Gabere)")

if P_UNIFIED_OLD.exists():
    sub = old[old.sequence.isin(leak)]
    print("\nLabels of leaked sequences in amplexus_v1_unified:")
    print(sub.amp.value_counts().to_string())
    rep["leaked_label_counts"] = {str(k): int(v)
                                  for k, v in sub.amp.value_counts().items()}

# Gabere's own labels for the leaked ones, if the header encodes them
pos_hdr = sum(1 for s in leak if re.search(r"pos|amp|_1\b", gab.get(s, ""), re.I))
print(f"\nGabere headers of leaked seqs matching /pos|amp/: {pos_hdr:,} / {len(leak):,}")
rep["leaked_gabere_positive_headers"] = pos_hdr
rep["gabere_total"] = len(gseqs)
rep["leak_total"] = len(leak)

# ---------------------------------------------------------------- outputs
(BASE / "test_sets" / "gabere_leaked_exact.txt").write_text("\n".join(sorted(leak)))
clean = BASE / "test_sets" / "gabere_clean.fasta"
with open(clean, "w") as fh:
    for s, h in gab.items():
        if s not in leak:
            fh.write(f">{h}\n{s}\n")
print(f"\nwrote {clean}  ({len(gseqs)-len(leak):,} sequences)")
print(f"wrote {BASE/'test_sets'/'gabere_leaked_exact.txt'}")

(BASE / "GABERE_LEAK_AUDIT.json").write_text(json.dumps(rep, indent=2))
print(f"wrote {BASE/'GABERE_LEAK_AUDIT.json'}")

print("\nNEXT: re-run benchmark.py on gabere_clean.fasta against the LOCKED B2.")
print("Read-only. Do not retrain anything until that number is in hand.")
