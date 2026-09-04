"""Gate 3: verify backward pass reaches every B2 LanguageExpert parameter."""
import sys
sys.path.insert(0, '/home/sutripa/AMP_peptide_testing_model/amplexus')

import torch
import torch.nn.functional as F
from amplexus.model import AMPlexus

print("=== Gate 3: gradient flow check ===\n")

model = AMPlexus(use_chem=True,
                 cache_path="/home/sutripa/AMP_peptide_testing_model/amplexus/data/esm2_residue_cache.pt",
                 device="cpu").train()  # train mode so dropout active

# Same 3 cached sequences as Gate 2 — varied length to exercise the GRU
cache_keys = list(model._cache.keys())
by_len = sorted(cache_keys, key=len)
batch_seqs = [by_len[100], by_len[len(by_len)//2], by_len[-100]]
print(f"Batch sizes: {[len(s) for s in batch_seqs]}\n")

# Forward
residues, mask = model.embed_sequences(batch_seqs)
B = 3
physio = torch.randn(B, 33)
topo = torch.randn(B, 8)
chem_emb = torch.randn(B, 256)
out = model((residues, mask), physio, topo, chem_emb)

# Dummy target + masked BCE on AMP head only (mirrors training loss structure)
target = torch.tensor([1.0, 0.0, 1.0])
loss = F.binary_cross_entropy_with_logits(out.logits["amp"], target)
print(f"Forward loss: {loss.item():.4f}")

# Backward
loss.backward()
print("Backward called.\n")

# Inspect gradients on every parameter group; what matters most is LanguageExpert
groups = {
    "language.proj_in":  model.language.proj_in,
    "language.gru":      model.language.gru,
    "language.attn":     model.language.attn_score,
    "language.proj_out": model.language.proj_out,
    "language.norm":     model.language.norm,
    "physio":            model.physio,
    "topo":              model.topo,
    "chem":              model.chem,
    "gate.scorer":       model.gate.scorer,
    "gate.mixer":        model.gate.mixer,
    "trunk":             model.trunk,
    "heads.amp":         model.heads["amp"],
    "heads.cpp":         model.heads["cpp"],
    "heads.hemolytic":   model.heads["hemolytic"],
}

print(f"{'group':<20} {'#params':>10} {'has_grad':>10} {'grad_norm':>12} {'max_abs':>12}")
print("-" * 70)
all_ok = True
for name, module in groups.items():
    if module is None:
        continue
    params = list(module.parameters())
    n_params = sum(p.numel() for p in params)
    grads = [p.grad for p in params if p.grad is not None]
    has_grad = len(grads) == sum(1 for _ in params)
    if grads:
        grad_norm = torch.cat([g.flatten() for g in grads]).norm().item()
        grad_max = max(g.abs().max().item() for g in grads)
    else:
        grad_norm, grad_max = 0.0, 0.0
    flag = "OK" if has_grad and grad_norm > 0 else "ZERO"
    if flag == "ZERO":
        all_ok = False
    print(f"{name:<20} {n_params:>10,} {flag:>10} {grad_norm:>12.4e} {grad_max:>12.4e}")

# AMP head should have meaningful gradient since the loss was on AMP only.
# CPP and Hemo heads should have ZERO gradient (no loss on them).
amp_grad = sum(p.grad.norm().item() for p in model.heads["amp"].parameters() if p.grad is not None)
cpp_grad = sum(p.grad.norm().item() for p in model.heads["cpp"].parameters() if p.grad is not None)
hemo_grad = sum(p.grad.norm().item() for p in model.heads["hemolytic"].parameters() if p.grad is not None)

print(f"\nAuxiliary head check (loss was AMP-only):")
print(f"  amp head grad norm:        {amp_grad:.4e}  (should be > 0)")
print(f"  cpp head grad norm:        {cpp_grad:.4e}  (should be 0 — no CPP loss)")
print(f"  hemolytic head grad norm:  {hemo_grad:.4e}  (should be 0 — no Hemo loss)")

# Final verdict
print()
language_groups = ["language.proj_in", "language.gru", "language.attn",
                   "language.proj_out", "language.norm"]
print("LanguageExpert: every submodule must have non-zero gradient (B2's whole point)")
lang_ok = all(any(p.grad is not None and p.grad.norm().item() > 0
                  for p in groups[g].parameters()) for g in language_groups)
print(f"  -> {'PASS' if lang_ok else 'FAIL'}")

if all_ok and lang_ok and amp_grad > 0:
    print("\n✓ Gate 3 passed: gradients flow to every trainable parameter.")
else:
    print("\n✗ Gate 3 FAILED. See above — paste output, do not proceed to Gate 4.")
