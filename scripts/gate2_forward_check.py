"""Gate 2: verify B2 LanguageExpert and AMPlexus forward produce correct shapes.

NOTE: this check FAILS against the original frozen ESM-2 cache, which
truncates at 62 residues (tokenizer max_length=64 minus BOS/EOS). That
failure is the documented defect -- see docs/RESULTS_FROZEN.md,
CORRECTION 2026-09-03. It PASSES against esm2_merged_fulllen.pt.
"""
import sys
sys.path.insert(0, '/home/sutripa/AMP_peptide_testing_model/amplexus')

import torch
from amplexus.model import AMPlexus, LanguageExpert, LATENT_DIM

print("=== Gate 2: forward pass shape check ===\n")

# Build the model (loads cache)
model = AMPlexus(use_chem=True,
                 cache_path="/home/sutripa/AMP_peptide_testing_model/amplexus/data/esm2_residue_cache.pt",
                 device="cpu").eval()

# Pick 3 cached sequences of varied length
cache_keys = list(model._cache.keys())
by_len = sorted(cache_keys, key=len)
batch_seqs = [by_len[100], by_len[len(by_len)//2], by_len[-100]]
print(f"Batch sequences:")
for s in batch_seqs:
    print(f"  {s[:30]}{'...' if len(s)>30 else '':<3}  L={len(s)}")
print()

# embed_sequences -> (residues, mask)
residues, mask = model.embed_sequences(batch_seqs)
print(f"residues: shape={tuple(residues.shape)}  dtype={residues.dtype}")
print(f"mask:     shape={tuple(mask.shape)}      dtype={mask.dtype}")
print(f"mask sum per row: {mask.sum(1).tolist()}  (should match seq lengths)")
assert residues.shape[0] == 3, "batch dim wrong"
assert residues.shape[2] == 1280, "hidden dim wrong"
assert mask.shape == residues.shape[:2], "mask shape wrong"
for i in range(3):
    assert mask.sum(1)[i].item() == len(batch_seqs[i]), f"mask length wrong at i={i}"

# LanguageExpert alone
lang_out = model.language(residues, mask)
print(f"\nLanguageExpert output: shape={tuple(lang_out.shape)}  (expected (3, {LATENT_DIM}))")
assert lang_out.shape == (3, LATENT_DIM), "LanguageExpert output shape wrong"
assert not torch.isnan(lang_out).any(), "NaN in LanguageExpert output"

# Full forward
B = 3
physio = torch.randn(B, 33)
topo = torch.randn(B, 8)
chem_emb = torch.randn(B, 256)
out = model((residues, mask), physio, topo, chem_emb)
print(f"\nFull forward:")
for t, logit in out.logits.items():
    print(f"  {t:<10} logit shape={tuple(logit.shape)}  values={[round(v,3) for v in logit.tolist()]}")
print(f"  gate weights:")
for i, row in enumerate(out.gate_weights.tolist()):
    print(f"    row {i}: {[round(v,3) for v in row]}")
assert all(out.logits[t].shape == (3,) for t in out.logits)
assert out.gate_weights.shape == (3, 4)
assert not any(torch.isnan(v).any() for v in out.logits.values())

# Parameter count sanity
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nParam count: total={total:,}  trainable={trainable:,}")
print(f"(B2 expected: ~600k for LanguageExpert + ~80k other experts/gate/trunk/heads)")

print("\n✓ Gate 2 passed: shapes correct, no NaN, ready for gradient flow check (Gate 3).")
