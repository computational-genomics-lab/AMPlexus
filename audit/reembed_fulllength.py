#!/usr/bin/env python3
"""
reembed_fulllength.py — isolate truncation from population difficulty.

THE PROBLEM. The frozen ESM-2 cache truncates at 62 residues. On the Gabere
novel stratum this affects 61.76% of positives and 15.13% of negatives. The
matched/novel AUROC gap is 0.1103 at full length and 0.0121 when restricted to
sequences <= 62 aa -- but that restriction removes both the truncation AND the
long-protein subpopulation, so it cannot tell the two apart.

THIS TEST. Re-embed every sequence in a stratum at FULL length into a separate
cache file, then re-score the SAME stratum. Population identical, truncation
removed. Interpretation:

  novel AUROC rises toward ~0.85  -> truncation caused the gap
  novel AUROC stays near 0.7432   -> long sequences are genuinely harder;
                                     the <=62 result merely dropped hard cases
  intermediate                     -> both contribute; report the decomposition

The frozen cache is NOT modified. A new standalone cache is written and passed
via --cache_path.

    python3 reembed_fulllength.py --stratum novel
    python3 reembed_fulllength.py --stratum matched
"""
import argparse, hashlib, sys
from pathlib import Path
import torch

BASE   = Path("~/AMP_peptide_testing_model").expanduser()
FROZEN = BASE / "amplexus" / "data" / "esm2_residue_cache.pt"
ESM    = "facebook/esm2_t33_650M_UR50D"

ap = argparse.ArgumentParser()
ap.add_argument("--stratum", choices=["novel", "matched"], required=True)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--max_len", type=int, default=1024,
                help="tokenizer max_length; 1024 covers the 149 aa corpus max")
a = ap.parse_args()

SRC = BASE / "test_sets" / f"gabere_clean_{a.stratum}_train_only.fasta"
OUT = BASE / "amplexus" / "data" / f"esm2_fulllen_{a.stratum}.pt"
if not SRC.exists():
    sys.exit(f"missing {SRC}")


def read_fa(p):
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


recs = read_fa(SRC)
seqs = sorted({s for _, s in recs})
lens = [len(s) for s in seqs]
n_long = sum(1 for L in lens if L > 62)
print(f"{a.stratum}: {len(recs):,} records, {len(seqs):,} unique sequences")
print(f"  length {min(lens)}-{max(lens)}, mean {sum(lens)/len(lens):.1f}")
print(f"  currently truncated in the frozen cache: {n_long:,} "
      f"({100*n_long/len(seqs):.1f}%)")

sha_before = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
print(f"[frozen] sha256 {sha_before[:16]}... (must not change)")

from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained(ESM)
esm = AutoModel.from_pretrained(ESM).eval()
print(f"[esm2] {ESM}, max_length={a.max_len}")

cache, done = {}, 0
order = sorted(seqs, key=len)          # length-sort to minimise padding
with torch.no_grad():
    for i in range(0, len(order), a.batch):
        chunk = order[i:i + a.batch]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  truncation=True, max_length=a.max_len,
                  add_special_tokens=True)
        out = esm(**enc).last_hidden_state
        for j, s in enumerate(chunk):
            res = out[j, 1:1 + len(s)].to(torch.float16)
            assert res.shape[0] == len(s), \
                f"still truncated: {len(s)} aa -> {res.shape[0]} rows"
            cache[s] = res
        done += len(chunk)
        if (i // a.batch) % 25 == 0:
            print(f"   {done:,}/{len(order):,}", flush=True)

torch.save(cache, OUT)
print(f"\n[wrote] {OUT}  ({len(cache):,} entries, full length, no truncation)")
assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == sha_before, \
    "FROZEN CACHE MUTATED -- restore immediately"
print("[frozen] sha256 unchanged")

print(f"""
NEXT -- re-score the SAME stratum with full-length embeddings:

  python3 benchmark.py \\
    --checkpoint amplexus/checkpoints/best_model_b2.pt \\
    --cache_path {OUT} \\
    --gabere {SRC} 2>&1 | grep "Gabere-Noble"

Compare against the truncated-cache figures:
  matched 0.8535   novel 0.7432
and against the <=62 aa subset:
  matched 0.8596   novel 0.8475

If --cache_path replaces rather than supplements the frozen cache, the internal
test set will fail with a KeyError before reaching the Gabere block. That is
expected; read the Gabere line only, or pass --skip_internal if available.
""")
