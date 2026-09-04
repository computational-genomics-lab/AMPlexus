#!/usr/bin/env python3
"""
add_sanity_seqs_to_overlay.py — embed the two skipped reference peptides into
the OVERLAY cache so the sanity check runs all five.

The one that matters is the random low-complexity control. It is the only check
in your suite that would catch an AMP head scoring sequence noise above real
antimicrobials — the exact failure Aditya's classifier has (random peptides
0.763 vs training positives 0.753). You are currently skipping it.

The frozen base cache is NEVER touched. Overlay only.

  PYTHONPATH=amplexus TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    python3 add_sanity_seqs_to_overlay.py
"""
import hashlib, shutil, sys
from pathlib import Path
import torch

BASE    = Path("~/AMP_peptide_testing_model").expanduser()
FROZEN  = BASE / "amplexus" / "data" / "esm2_residue_cache.pt"
OVERLAY = BASE / "amplexus" / "data" / "esm2_residue_cache_generated.pt"
MODEL   = "facebook/esm2_t33_650M_UR50D"

SEQS = {
    "Insulin A-chain":  "GIVEQCCTSICSLYQLENYCN",
    "Random low-Z":     "SSSSSSSSSSSSSSSSSSS",
}

assert FROZEN.exists(), f"missing frozen cache: {FROZEN}"
frozen_sha_before = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
print(f"[frozen] {FROZEN.name} sha256 {frozen_sha_before[:16]}…  (must not change)")

overlay = torch.load(OVERLAY, map_location="cpu") if OVERLAY.exists() else {}
print(f"[overlay] {len(overlay):,} entries before")

todo = {k: v for k, v in SEQS.items() if v not in overlay}
frozen_keys = set(torch.load(FROZEN, map_location="cpu").keys())
todo = {k: v for k, v in todo.items() if v not in frozen_keys}
if not todo:
    sys.exit("both sequences already cached — nothing to do")
print(f"[todo] {list(todo)}")

from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained(MODEL)
esm = AutoModel.from_pretrained(MODEL).eval()
print(f"[esm2] loaded {MODEL}")

if OVERLAY.exists():
    shutil.copy2(OVERLAY, OVERLAY.with_suffix(".pt.bak"))

with torch.no_grad():
    for name, s in todo.items():
        enc = tok(s, return_tensors="pt", add_special_tokens=True)
        out = esm(**enc).last_hidden_state[0]     # [L+2, 1280]
        res = out[1:-1].to(torch.float16)          # strip BOS/EOS
        assert res.shape[0] == len(s), \
            f"{name}: {res.shape[0]} residues for length {len(s)}"
        overlay[s] = res
        print(f"  + {name:<18} len={len(s):>3}  shape={tuple(res.shape)}  "
              f"dtype={res.dtype}")

torch.save(overlay, OVERLAY)
print(f"[overlay] {len(overlay):,} entries after -> {OVERLAY}")

frozen_sha_after = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
assert frozen_sha_after == frozen_sha_before, "FROZEN CACHE WAS MUTATED — revert"
print("[frozen] sha256 unchanged ✓")
print("\nNow re-run: python3 benchmark.py "
      "--checkpoint amplexus/checkpoints/best_model_b2.pt --gabere "
      "test_sets/gabere_clean_novel_train_only.fasta")
print("Expect 5/5 attempted. If 'Random low-Z' scores AMP > ~0.5, stop and "
      "tell me — that is a Reading-2 failure and it invalidates the "
      "generation-track consensus filter.")
