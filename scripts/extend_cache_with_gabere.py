"""Extend residue cache to cover Gabere-Noble sequences."""
import os, time
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from pathlib import Path
from Bio import SeqIO
from transformers import AutoTokenizer, AutoModel

ROOT = Path.home() / "AMP_peptide_testing_model"
CACHE_PATH = ROOT / "amplexus" / "data" / "esm2_residue_cache.pt"
GABERE_FILES = [
    ROOT / "test_sets" / "gabere_noble_2017.fasta",
    ROOT / "results" / "gabere_matched.fasta",
    ROOT / "results" / "gabere_novel.fasta",
]

print("Loading existing cache...")
cache = torch.load(CACHE_PATH, map_location="cpu")
print(f"  existing entries: {len(cache):,}")

# Collect new sequences not already cached
new_seqs = set()
for f in GABERE_FILES:
    if not f.exists():
        print(f"  skip (missing): {f}")
        continue
    for rec in SeqIO.parse(str(f), "fasta"):
        s = str(rec.seq).upper().strip()
        if s and s not in cache:
            new_seqs.add(s)
new_seqs = sorted(new_seqs)
print(f"  new sequences to add: {len(new_seqs):,}")

if not new_seqs:
    print("Cache already covers all Gabere sequences. Nothing to do.")
    raise SystemExit(0)

print("Loading ESM-2 650M...")
tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
model = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D").eval()
for p in model.parameters():
    p.requires_grad = False

BATCH = 8
MAX_LEN = 64
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(new_seqs), BATCH):
        batch = new_seqs[i:i+BATCH]
        toks = tok(batch, return_tensors="pt", padding=True,
                   truncation=True, max_length=MAX_LEN)
        out = model(**toks).last_hidden_state
        mask = toks["attention_mask"].bool()
        for j, seq in enumerate(batch):
            L = mask[j].sum().item()
            resi = out[j, 1:L-1].clone().to(torch.float16)
            cache[seq] = resi
        if (i // BATCH) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + len(batch)) / max(elapsed, 1)
            eta = (len(new_seqs) - i - len(batch)) / max(rate, 1)
            print(f"  {i+len(batch):>6}/{len(new_seqs)}  ({rate:.1f} seq/s, ETA {eta/60:.1f} min)")

print(f"\nSaving updated cache to {CACHE_PATH}")
torch.save(cache, CACHE_PATH)
size_gb = CACHE_PATH.stat().st_size / 1e9
print(f"  size: {size_gb:.2f} GB  entries: {len(cache):,}")
print(f"  total time: {(time.time()-t0)/60:.1f} min")
