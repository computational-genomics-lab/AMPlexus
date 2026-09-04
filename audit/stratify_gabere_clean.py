#!/usr/bin/env python3
"""
stratify_gabere_clean.py — split gabere_clean.fasta into matched / novel at 40%
identity, defined against B2's ACTUAL TRAINING SET (train.csv), not the unified
pool.

Why this matters: the unified pool (18,913) includes val and test sequences that
B2 never trained on. Calling a Gabere sequence "matched" because it resembles a
held-out sequence is the wrong definition. This reports both so you can see how
much it moves.

Read-only w.r.t. anything frozen. Run from ~/AMP_peptide_testing_model/.
    python3 stratify_gabere_clean.py
"""

import json, subprocess, sys
from pathlib import Path
import pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
TS   = BASE / "test_sets"
GAB  = TS / "gabere_clean.fasta"
WORK = BASE / "unified" / "_strat"

REFS = {
    "train_only":   BASE / "unified" / "train.csv",       # correct definition
    "unified_pool": BASE / "unified" / "amplexus_training_unified.csv",
}
IDENT, WORD, THREADS = 0.40, 2, 16


def read_fasta(p):
    out, hdr, cur = [], None, []
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            if hdr is not None and cur:
                out.append((hdr, "".join(cur)))
            hdr, cur = line[1:], []
        elif line:
            cur.append(line.upper())
    if hdr is not None and cur:
        out.append((hdr, "".join(cur)))
    return out


def write_fasta(pairs, p):
    with open(p, "w") as fh:
        for h, s in pairs:
            fh.write(f">{h}\n{s}\n")


def seqs_from_csv(p):
    d = pd.read_csv(p)
    c = next((x for x in ("sequence", "seq", "Sequence") if x in d.columns), None)
    if c is None:
        sys.exit(f"{p}: no sequence column")
    return sorted(set(d[c].astype(str).str.upper().str.strip()))


WORK.mkdir(parents=True, exist_ok=True)
gab = read_fasta(GAB)
print(f"clean Gabere: {len(gab):,}")
pos = sum(1 for h, _ in gab if "AMP=1" in h.upper())
print(f"  positives {pos:,} / negatives {len(gab)-pos:,} "
      f"(prevalence {100*pos/len(gab):.2f}%)")

write_fasta(gab, WORK / "gab.fa")
rep = {"n_clean": len(gab), "n_pos": pos, "refs": {}}

for name, path in REFS.items():
    if not path.exists():
        print(f"[skip] {name}: {path} missing")
        continue
    ref = seqs_from_csv(path)
    write_fasta([(f"r{i}", s) for i, s in enumerate(ref)], WORK / f"{name}.fa")
    out = WORK / f"gab_novel_{name}.fa"
    cmd = ["cd-hit-2d", "-i", str(WORK / f"{name}.fa"), "-i2", str(WORK / "gab.fa"),
           "-o", str(out), "-c", str(IDENT), "-n", str(WORD),
           "-M", "16000", "-T", str(THREADS), "-d", "0"]
    print(f"\n[{name}] ref={len(ref):,}  running cd-hit-2d ...")
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except Exception as e:
        print(f"  FAILED: {e}")
        continue

    novel = read_fasta(out)
    novel_set = {s for _, s in novel}
    matched = [(h, s) for h, s in gab if s not in novel_set]

    np_ = sum(1 for h, _ in novel if "AMP=1" in h.upper())
    mp_ = sum(1 for h, _ in matched if "AMP=1" in h.upper())

    write_fasta(matched, TS / f"gabere_clean_matched_{name}.fasta")
    write_fasta(novel,   TS / f"gabere_clean_novel_{name}.fasta")

    print(f"  matched {len(matched):,}  ({mp_:,} pos, prev {100*mp_/max(len(matched),1):.2f}%)")
    print(f"  novel   {len(novel):,}  ({np_:,} pos, prev {100*np_/max(len(novel),1):.2f}%)")
    if np_ < 30:
        print("  !! fewer than 30 novel positives — AUROC on this stratum will be "
              "very wide; report the CI, not the point estimate")
    rep["refs"][name] = {"ref_n": len(ref),
                         "matched": len(matched), "matched_pos": mp_,
                         "novel": len(novel), "novel_pos": np_}

(BASE / "GABERE_STRATA_CLEAN.json").write_text(json.dumps(rep, indent=2))
print(f"\nwrote {BASE/'GABERE_STRATA_CLEAN.json'}")
print("\nNEXT — run each stratum through the locked B2, then the ablation:")
print("  python3 benchmark.py --checkpoint amplexus/checkpoints/best_model_b2.pt \\")
print("      --gabere test_sets/gabere_clean_matched_train_only.fasta")
print("  python3 benchmark.py --checkpoint amplexus/checkpoints/best_model_b2.pt \\")
print("      --gabere test_sets/gabere_clean_novel_train_only.fasta")
print("  python3 ablation_b2_ci.py   # re-point at the clean strata first")
