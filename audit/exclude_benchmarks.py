#!/usr/bin/env python3
"""
exclude_benchmarks.py — remove EXACT benchmark sequences from the B3 corpus.

This is the durable fix for the defect that started this: split_40pct_identity.py
never checked the training corpus against held-out benchmarks, so 803 Gabere and
304 CPP924 positives ended up in train.csv.

EXACT matches only. Homologs are deliberately KEPT — the matched/novel
stratification is defined by 40% identity to the training set, so removing
homologs would destroy the matched stratum and the mechanistic result with it.

Run BEFORE splitting. Writes a new corpus; the input is untouched.

    python3 exclude_benchmarks.py
"""
import hashlib, json
from pathlib import Path
import pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
IN   = BASE / "unified" / "amplexus_training_b3gen.csv"
OUT  = BASE / "unified" / "amplexus_training_b3gen_noleak.csv"

BENCHMARKS = {
    "gabere_noble_2017": BASE / "test_sets" / "gabere_noble_2017.fasta",
    "cpp924":            BASE / "test_sets" / "cpp924.csv",
}


def load(p):
    if not p.exists():
        print(f"  [warn] missing {p.name} — NOT excluded")
        return set()
    if p.suffix.lower() in (".fasta", ".fa", ".txt"):
        out, cur = set(), []
        for line in open(p):
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    out.add("".join(cur).upper()); cur = []
            elif line:
                cur.append(line)
        if cur:
            out.add("".join(cur).upper())
        return out
    d = pd.read_csv(p)
    c = next((x for x in ("sequence", "seq", "Sequence") if x in d.columns), None)
    return set(d[c].astype(str).str.upper().str.strip()) if c else set()


df = pd.read_csv(IN)
df["sequence"] = df.sequence.astype(str).str.upper().str.strip()
print(f"corpus in: {len(df):,}  ({IN.name})")

rep, allbench = {}, set()
for name, p in BENCHMARKS.items():
    s = load(p)
    inter = s & set(df.sequence)
    sub = df[df.sequence.isin(inter)]
    rep[name] = {"benchmark_n": len(s), "overlap": len(inter),
                 "amp_pos": int((sub.amp == 1).sum()),
                 "amp_neg": int((sub.amp == 0).sum()),
                 "cpp_pos": int((sub.cpp == 1).sum()),
                 "cpp_neg": int((sub.cpp == 0).sum())}
    allbench |= s
    print(f"  {name:<22} n={len(s):>7,}  overlap={len(inter):>5,}  "
          f"(amp+ {rep[name]['amp_pos']}, amp- {rep[name]['amp_neg']}, "
          f"cpp+ {rep[name]['cpp_pos']})")

clean = df[~df.sequence.isin(allbench)].reset_index(drop=True)
removed = len(df) - len(clean)
print(f"\nremoved {removed:,}  ->  corpus out: {len(clean):,}")

print("\nlabel balance after exclusion:")
print(f"  amp   pos {int((clean.amp==1).sum()):>6,}  neg {int((clean.amp==0).sum()):>6,}  "
      f"ratio {(clean.amp==1).sum()/max((clean.amp==0).sum(),1):.2f}:1")
print(f"  cpp   pos {int((clean.cpp==1).sum()):>6,}  neg {int((clean.cpp==0).sum()):>6,}")
if "src" in clean.columns:
    print("\nsurvivors by source:")
    print(clean.src.value_counts().to_string())

assert not (set(clean.sequence) & allbench), "exclusion failed"
clean.to_csv(OUT, index=False)
print(f"\nwrote {OUT}")
print(f"sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")

rep["totals"] = {"in": len(df), "removed": removed, "out": len(clean)}
(BASE / "B3_BENCHMARK_EXCLUSION.json").write_text(json.dumps(rep, indent=2))
print(f"wrote {BASE/'B3_BENCHMARK_EXCLUSION.json'}")
print("\nNEXT (do not skip, and do not run CD-HIT on the un-excluded corpus):")
print(f"  cd-hit -i <fasta of {OUT.name}> -o unified/b3gen_dedup90.fasta "
      "-c 0.90 -n 5 -M 16000 -T 16 -d 0")
