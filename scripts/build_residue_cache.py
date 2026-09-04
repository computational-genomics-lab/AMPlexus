"""
build_residue_cache.py — precompute per-residue ESM-2 embeddings for B2.

Reads train_v3.csv + val_v3.csv + test_v3.csv, forwards every sequence
through frozen ESM-2 650M, saves a single .pt file mapping
sequence string -> per-residue tensor [L, 1280] (CPU, float16 to save space).

This runs ONCE. Training reloads from cache every epoch.
"""
import torch
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
import os, time

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path.home() / "AMP_peptide_testing_model"
UNIFIED = ROOT / "unified"
CACHE_PATH = ROOT / "amplexus" / "data" / "esm2_residue_cache.pt"
CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
BATCH_SIZE = 8
MAX_LEN = 64  # all peptides <=60 + special tokens

print(f"Loading {MODEL_NAME} (frozen, eval mode)...")
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).eval()
for p in model.parameters():
    p.requires_grad = False
print(f"  params: {sum(p.numel() for p in model.parameters()):,}")

# Collect every unique sequence across all splits
seqs = set()
for fname in ["train_v3.csv", "val_v3.csv", "test_v3.csv"]:
    df = pd.read_csv(UNIFIED / fname)
    seqs.update(df["sequence"].str.upper().str.strip().tolist())
seqs = sorted(seqs)
print(f"Unique sequences across train+val+test: {len(seqs):,}")

cache = {}
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(seqs), BATCH_SIZE):
        batch = seqs[i:i+BATCH_SIZE]
        toks = tok(batch, return_tensors="pt", padding=True,
                   truncation=True, max_length=MAX_LEN)
        out = model(**toks).last_hidden_state  # [B, L, 1280]
        mask = toks["attention_mask"].bool()    # [B, L]
        for j, seq in enumerate(batch):
            L = mask[j].sum().item()
            # Strip CLS (pos 0) and EOS (pos L-1); keep only real residues
            resi = out[j, 1:L-1].clone().to(torch.float16)  # [L-2, 1280]
            cache[seq] = resi
        if (i // BATCH_SIZE) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + len(batch)) / max(elapsed, 1)
            eta = (len(seqs) - i - len(batch)) / max(rate, 1)
            print(f"  {i+len(batch):>6}/{len(seqs)}  "
                  f"({rate:.1f} seq/s, ETA {eta/60:.1f} min)")

print(f"\nSaving cache to {CACHE_PATH}")
torch.save(cache, CACHE_PATH)
size_gb = CACHE_PATH.stat().st_size / 1e9
print(f"  size: {size_gb:.2f} GB")
print(f"  entries: {len(cache):,}")
print(f"  total time: {(time.time()-t0)/60:.1f} min")

# Verification gate 1: reload and check shapes
print("\n--- Verification gate 1: reload and shape check ---")
reloaded = torch.load(CACHE_PATH, map_location="cpu")
assert len(reloaded) == len(cache), "entry count mismatch on reload"
sample_seq = seqs[0]
sample_tensor = reloaded[sample_seq]
print(f"Sample sequence: {sample_seq}")
print(f"  shape: {tuple(sample_tensor.shape)}  (expected [{len(sample_seq)}, 1280])")
print(f"  dtype: {sample_tensor.dtype}  (expected torch.float16)")
assert sample_tensor.shape == (len(sample_seq), 1280), "shape mismatch"
assert sample_tensor.dtype == torch.float16, "dtype mismatch"
print("\n✓ Cache built and verified.")
