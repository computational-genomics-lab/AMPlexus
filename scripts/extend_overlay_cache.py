#!/usr/bin/env python3
"""
extend_overlay_cache.py — batch-embed any sequence file into the ESM-2 OVERLAY.

Generalises add_sanity_seqs_to_overlay.py. The frozen base cache is never
touched; its SHA-256 is asserted unchanged before and after.

    python3 extend_overlay_cache.py test_sets/cpp924_clean.csv
    python3 extend_overlay_cache.py test_sets/some.fasta --batch 32

Accepts .csv/.tsv (needs a 'sequence' column) or .fasta/.fa/.txt (FASTA).
Skips anything already in the frozen cache or the overlay, so it is safe to
re-run.
"""
import argparse, hashlib, re, shutil, sys
from pathlib import Path
import torch

BASE    = Path("~/AMP_peptide_testing_model").expanduser()
FROZEN  = BASE / "amplexus" / "data" / "esm2_residue_cache.pt"
OVERLAY = BASE / "amplexus" / "data" / "esm2_residue_cache_generated.pt"
ESM     = "facebook/esm2_t33_650M_UR50D"
VALID   = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--column", default="sequence")
a = ap.parse_args()

p = Path(a.path)
if not p.is_absolute():
    p = BASE / p
if not p.exists():
    sys.exit(f"missing {p}")

# ---- load sequences -------------------------------------------------------
if p.suffix.lower() in (".csv", ".tsv"):
    import pandas as pd
    df = pd.read_csv(p, sep="\t" if p.suffix.lower() == ".tsv" else ",")
    if a.column not in df.columns:
        sys.exit(f"{p.name}: no '{a.column}' column. Got {list(df.columns)[:8]}")
    seqs = df[a.column].astype(str).str.upper().str.strip().tolist()
else:
    seqs, cur = [], []
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur).upper()); cur = []
        elif line:
            cur.append(line)
    if cur:
        seqs.append("".join(cur).upper())

seqs = sorted(set(seqs))
bad = [s for s in seqs if not VALID.match(s)]
if bad:
    print(f"[skip] {len(bad)} sequences with non-canonical residues")
    seqs = [s for s in seqs if VALID.match(s)]
print(f"[input] {len(seqs):,} unique canonical sequences from {p.name}")

# ---- what's missing -------------------------------------------------------
sha_before = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
print(f"[frozen] sha256 {sha_before[:16]}…  ({FROZEN.name})")
have = set(torch.load(FROZEN, map_location="cpu").keys())
overlay = torch.load(OVERLAY, map_location="cpu") if OVERLAY.exists() else {}
print(f"[overlay] {len(overlay):,} entries before")
todo = [s for s in seqs if s not in have and s not in overlay]
print(f"[todo] {len(todo):,} to embed "
      f"({len(seqs)-len(todo):,} already cached)")
if not todo:
    sys.exit("nothing to do")

# ---- embed ----------------------------------------------------------------
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained(ESM)
esm = AutoModel.from_pretrained(ESM).eval()
print(f"[esm2] {ESM}")

if OVERLAY.exists():
    shutil.copy2(OVERLAY, OVERLAY.with_suffix(".pt.bak"))
    print(f"[backup] {OVERLAY.name}.bak")

todo.sort(key=len)                      # length-sort minimises padding waste
with torch.no_grad():
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=True)
        out = esm(**enc).last_hidden_state
        for j, s in enumerate(chunk):
            res = out[j, 1:1 + len(s)].to(torch.float16)
            assert res.shape[0] == len(s), f"{s[:20]}: {res.shape[0]} vs {len(s)}"
            overlay[s] = res
        if (i // a.batch) % 10 == 0:
            print(f"   {min(i+a.batch, len(todo)):,}/{len(todo):,}", flush=True)

torch.save(overlay, OVERLAY)
print(f"[overlay] {len(overlay):,} entries after")
assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == sha_before, \
    "FROZEN CACHE MUTATED — restore from backup immediately"
print("[frozen] sha256 unchanged")
missing = [s for s in seqs if s not in overlay and s not in have]
assert not missing, f"{len(missing)} sequences still uncached"
print(f"[verify] all {len(seqs):,} input sequences now resolvable")
