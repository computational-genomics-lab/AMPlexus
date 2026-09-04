#!/usr/bin/env python3
"""
Stratified bootstrap 95% CIs for B2 on Gabere-Noble matched / novel strata.

Inference-only. Loads the LOCKED B2 checkpoint exactly the way benchmark.py does,
scores each stratified FASTA ONCE (freezing per-sequence AMP probabilities),
then stratified-resamples positives and negatives separately to build the CI.

Path X intact: no retraining, checkpoint untouched, no new data.

Point estimates printed first MUST land near your locked numbers:
    matched  AUROC = 0.8941   novel  AUROC = 0.7323
within ~0.002 MC-dropout noise. If they don't, STOP — the wiring is wrong and
the CI would be meaningless.

Run (from project root):
  cd ~/AMP_peptide_testing_model
  PYTHONPATH=amplexus TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=20 numactl --cpunodebind=0 --membind=0 python3 bootstrap_ci_b2.py \
    --checkpoint amplexus/checkpoints/best_model_b2.pt.LOCKED \
    --gabere_matched results/gabere_matched.fasta \
    --gabere_novel   results/gabere_novel.fasta \
    --device cpu
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import yaml
from Bio import SeqIO
from sklearn.metrics import roc_auc_score, average_precision_score

# ── local imports — mirror benchmark.py's path setup ─────────────────────────
# Repo layout: scripts live in eval/ audit/ pipeline/ corpus/; the
# amplexus package is at the repo root, one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from amplexus.model import AMPlexus                      # noqa: E402
from amplexus.embeddings import ChemEmbedder             # noqa: E402
from amplexus.predict import AMPlexusPredictor           # noqa: E402

# ── CLI ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--config",        default="amplexus/config.yaml")
p.add_argument("--checkpoint",    default="amplexus/checkpoints/best_model_b2.pt.LOCKED")
p.add_argument("--cache_path",    default="amplexus/data/esm2_residue_cache.pt")
p.add_argument("--gabere_matched", default="results/gabere_matched.fasta")
p.add_argument("--gabere_novel",   default="results/gabere_novel.fasta")
p.add_argument("--n_boot",        type=int, default=1000)
p.add_argument("--mc_passes",     type=int, default=20)
p.add_argument("--seed",          type=int, default=42)
p.add_argument("--device",        default="cpu")
args = p.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)

cfg     = yaml.safe_load(open(args.config))
emb_cfg = cfg.get("embeddings", {})

# ── Build B2 model EXACTLY as benchmark.py does (lines 79–90) ─────────────────
print(f"[1/4] Loading LOCKED B2 model from {args.checkpoint} ...")
model = AMPlexus(use_chem=True, cache_path=args.cache_path, device=args.device)
ckpt  = torch.load(args.checkpoint, map_location=args.device)
state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
missing, unexpected = model.load_state_dict(state, strict=False)
if missing:
    print(f"      WARNING {len(missing)} missing keys: {missing[:5]}")
if unexpected:
    print(f"      WARNING {len(unexpected)} unexpected keys: {unexpected[:5]}")
model.to(args.device)

# ── Predictor (seq_embedder=None for B2; cache lives in the model) ───────────
# NOTE: this ChemEmbedder line is the ONE piece inferred from config, not seen
# in benchmark.py. If it errors, paste benchmark.py lines ~90-152 to correct it.
chem = ChemEmbedder(emb_cfg.get("chem_model", "DeepChem/ChemBERTa-77M-MLM"),
                    device=args.device)
predictor = AMPlexusPredictor(model, None, chem, device=args.device)

# ── Score one FASTA, return (probs, labels) using benchmark.py's label rule ───
def score_fasta(path: str):
    seqs, labels = [], []
    for rec in SeqIO.parse(path, "fasta"):
        seqs.append(str(rec.seq))
        d = rec.description.upper()
        labels.append(1 if ("AMP" in d and "NON" not in d) else 0)
    labels = np.array(labels, dtype=int)
    print(f"      {Path(path).name}: {len(seqs)} seqs "
          f"({labels.sum()} pos / {(labels==0).sum()} neg)")
    res   = predictor.classify(seqs, mc_passes=args.mc_passes)
    probs = np.array([r.amp_probability for r in res], dtype=float)
    return probs, labels

# ── Stratified bootstrap on frozen probs/labels ──────────────────────────────
def stratified_ci(probs, labels, n_boot, seed=0):
    rng     = np.random.default_rng(seed)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    point   = {
        "auroc": float(roc_auc_score(labels, probs)),
        "auprc": float(average_precision_score(labels, probs)),
        "n_pos": int(len(pos_idx)), "n_neg": int(len(neg_idx)),
    }
    aurocs, auprcs = [], []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        y, yp = labels[idx], probs[idx]
        if len(np.unique(y)) < 2:
            continue
        aurocs.append(roc_auc_score(y, yp))
        auprcs.append(average_precision_score(y, yp))
    def ci(a):
        a = np.array(a)
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
    point["auroc_ci95"] = ci(aurocs)
    point["auprc_ci95"] = ci(auprcs)
    return point

# ── Run both strata ──────────────────────────────────────────────────────────
print("[2/4] Scoring matched stratum (once) ...")
m_probs, m_labels = score_fasta(args.gabere_matched)
print("[3/4] Scoring novel stratum (once) ...")
n_probs, n_labels = score_fasta(args.gabere_novel)

print(f"[4/4] Stratified bootstrap ({args.n_boot} resamples) ...")
out = {
    "matched": stratified_ci(m_probs, m_labels, args.n_boot, seed=args.seed),
    "novel":   stratified_ci(n_probs, n_labels, args.n_boot, seed=args.seed + 1),
    "config":  {"checkpoint": args.checkpoint, "n_boot": args.n_boot,
                "mc_passes": args.mc_passes, "seed": args.seed},
}

print("\n" + "=" * 72)
print(f"{'Stratum':<10}{'n_pos':>7}{'n_neg':>7}  {'AUROC (95% CI)':>26}  {'AUPRC (95% CI)':>26}")
print("-" * 72)
for k in ("matched", "novel"):
    r = out[k]
    al, ah = r["auroc_ci95"]; pl, ph = r["auprc_ci95"]
    print(f"{k:<10}{r['n_pos']:>7}{r['n_neg']:>7}  "
          f"{r['auroc']:.4f} [{al:.4f},{ah:.4f}]  "
          f"{r['auprc']:.4f} [{pl:.4f},{ph:.4f}]")
print("=" * 72)
print("Locked references: matched AUROC 0.8941 | novel AUROC 0.7323")
print("Point estimates should match within ~0.002 (MC-dropout noise).")
print("KEY QUESTION: do the matched and novel AUROC CIs overlap?")
print("  No overlap  -> matched/novel gap is real; ablation story stands.")
print("  Overlap     -> gap is within noise; reframe paper as 'no sig. diff on novel'.")

Path("results").mkdir(exist_ok=True)
with open("results/bootstrap_ci_b2.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved -> results/bootstrap_ci_b2.json")
