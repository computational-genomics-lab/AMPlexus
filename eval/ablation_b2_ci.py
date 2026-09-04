#!/usr/bin/env python3
"""
B2 per-expert ablation with paired stratified bootstrap CIs on ΔAUROC.

Inference-only. Drops each expert from PlexusGate's routing (gate renormalizes
over survivors), scores Gabere matched + novel, and reports ΔAUROC vs the full
model with a 95% CI from a PAIRED stratified bootstrap (same resampled indices
score baseline and ablated each iteration, so the CI reflects the correlated
difference, not two independent intervals).

Path X intact: no retraining, LOCKED checkpoint untouched, no new data.

INTERPRETATION:
  ΔAUROC = ablated - baseline.  Negative => removing the expert HURTS (expert
  was helpful in the routing).  CI excludes 0 => the expert's contribution is
  statistically distinguishable.  CI includes 0 => not distinguishable.
  Because the gate renormalizes, this measures "remove expert from routing",
  NOT "expert's isolated contribution".

Run (from project root; use nohup — ~30-40 min for 5 conditions x 2 strata):
  cd ~/AMP_peptide_testing_model
  nohup bash -c "
  PYTHONPATH=amplexus TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=20 numactl --cpunodebind=0 --membind=0 python3 ablation_b2_ci.py \
    --checkpoint amplexus/checkpoints/best_model_b2.pt.LOCKED \
    --gabere_matched test_sets/gabere_clean_matched_train_only.fasta \
    --gabere_novel   test_sets/gabere_clean_novel_train_only.fasta \
    --device cpu" > results/ablation_b2_ci.log 2>&1 &
  tail -f results/ablation_b2_ci.log
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from Bio import SeqIO
from sklearn.metrics import roc_auc_score

# Repo layout: scripts live in eval/ audit/ pipeline/ corpus/; the
# amplexus package is at the repo root, one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from amplexus.model import AMPlexus                      # noqa: E402
from amplexus.embeddings import ChemEmbedder             # noqa: E402
from amplexus.predict import AMPlexusPredictor           # noqa: E402

# expert list order in AMPlexus.forward == _EXPERT_NAMES_4
EXPERTS = ("language", "physio", "topo", "chem")

# NOTE ON DEFAULTS (changed for publication):
#   --gabere_matched / --gabere_novel default to the DECONTAMINATED strata.
#   The original defaults were results/gabere_{matched,novel}.fasta, which are
#   contaminated: 1,260 of 2,097 Gabere-Noble positives appear verbatim in the
#   training corpus, ALL of them in the matched stratum (0 of 11,672 negatives
#   leaked). Published results use the clean strata. Running with the old
#   defaults reproduces inflated matched-stratum numbers.
#   See RESULTS_FROZEN.md, amendment 2026-08-21.

p = argparse.ArgumentParser()
p.add_argument("--config",         default="amplexus/config.yaml")
p.add_argument("--checkpoint",     default="amplexus/checkpoints/best_model_b2.pt.LOCKED")
p.add_argument("--cache_path",     default="amplexus/data/esm2_residue_cache.pt")
p.add_argument("--gabere_matched", default="test_sets/gabere_clean_matched_train_only.fasta")
p.add_argument("--gabere_novel",   default="test_sets/gabere_clean_novel_train_only.fasta")
p.add_argument("--n_boot",  type=int, default=1000)
p.add_argument("--mc_passes", type=int, default=20)
p.add_argument("--seed",    type=int, default=42)
p.add_argument("--device",  default="cpu")
args = p.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)
cfg     = yaml.safe_load(open(args.config))
emb_cfg = cfg.get("embeddings", {})

# ── Build B2 model + predictor (verified loader) ─────────────────────────────
print(f"[load] LOCKED B2 from {args.checkpoint}", flush=True)
model = AMPlexus(use_chem=True, cache_path=args.cache_path, device=args.device)
ckpt  = torch.load(args.checkpoint, map_location=args.device)
state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
# ABLATION_PATCH_APPLIED
_inc = model.load_state_dict(state, strict=False)
_missing = [k for k in _inc.missing_keys if "esm" not in k.lower()]
_unexpected = list(_inc.unexpected_keys)
if _missing or _unexpected:
    print("[FATAL] checkpoint/architecture mismatch")
    print(f"  missing    ({len(_missing)}): {_missing[:12]}")
    print(f"  unexpected ({len(_unexpected)}): {_unexpected[:12]}")
    raise SystemExit("refusing to run an ablation on a partially-loaded model")
_n_experts = len(getattr(model, "_EXPERT_NAMES_4", EXPERTS))
assert _n_experts == 4, f"expected 4 experts, model reports {_n_experts}"
print(f"[load] state_dict clean; {_n_experts} experts confirmed", flush=True)
model.to(args.device)
chem = ChemEmbedder(emb_cfg.get("chem_model", "DeepChem/ChemBERTa-77M-MLM"),
                    device=args.device)
predictor = AMPlexusPredictor(model, None, chem, device=args.device)

N_FULL = 4

# ── Install an ablatable gate: honors model.gate._ablate (index or None) ─────
# Drops the chosen expert from the list, renormalizes over survivors, then
# re-expands weights to full width with 0 in the ablated slot so predict.py's
# gate readout (which zips against 4 expert names) still works.
def install_ablatable_gate(m, n_full):
    gate = m.gate
    gate._ablate = None
    def forward(experts):
        ab = gate._ablate
        keep = [i for i in range(len(experts)) if i != ab] if ab is not None \
               else list(range(len(experts)))
        kept = [experts[i] for i in keep]
        stacked = torch.stack(kept, dim=1)               # [B, k, latent]
        scores  = gate.scorer(stacked).squeeze(-1)       # [B, k]
        w       = F.softmax(scores, dim=1)               # [B, k]
        fused   = (stacked * w.unsqueeze(-1)).sum(1)      # [B, latent]
        out     = gate.mixer(fused)
        B = stacked.shape[0]
        full = torch.zeros(B, n_full, device=w.device, dtype=w.dtype)
        for col, i in enumerate(keep):
            full[:, i] = w[:, col]
        return out, full
    gate.forward = forward
install_ablatable_gate(model, N_FULL)

# ── Parse FASTA once (labels are condition-independent) ──────────────────────
def parse_fasta(path):
    seqs, labels = [], []
    for rec in SeqIO.parse(path, "fasta"):
        seqs.append(str(rec.seq))
        d = rec.description.upper()
        if "AMP=1" in d:
            labels.append(1)
        elif "AMP=0" in d:
            labels.append(0)
        else:
            raise ValueError(f"unparseable Gabere header: {rec.description!r}")
    lab = np.array(labels, dtype=int)
    assert len(lab) == len(seqs) and lab.sum() > 0 and (lab == 0).sum() > 0, \
        f"{path}: degenerate labels ({lab.sum()}+/{(lab==0).sum()}-)"
    return seqs, lab

m_seqs, m_lab = parse_fasta(args.gabere_matched)
n_seqs, n_lab = parse_fasta(args.gabere_novel)
print(f"[data] matched {len(m_seqs)} ({m_lab.sum()}+/{(m_lab==0).sum()}-)  "
      f"novel {len(n_seqs)} ({n_lab.sum()}+/{(n_lab==0).sum()}-)", flush=True)

def score(seqs):
    res = predictor.classify(seqs, mc_passes=args.mc_passes)
    return np.array([r.amp_probability for r in res], dtype=float)

# ── Score every condition once; freeze probs ─────────────────────────────────
conditions = [("baseline", None)] + [(e, i) for i, e in enumerate(EXPERTS)]
probs = {"matched": {}, "novel": {}}
for name, idx in conditions:
    model.gate._ablate = idx
    torch.manual_seed(args.seed)            # hold MC noise comparable across conditions
    probs["matched"][name] = score(m_seqs)
    torch.manual_seed(args.seed)
    probs["novel"][name]   = score(n_seqs)
    am = roc_auc_score(m_lab, probs["matched"][name])
    an = roc_auc_score(n_lab, probs["novel"][name])
    print(f"[score] {name:<9}  matched AUROC={am:.4f}  novel AUROC={an:.4f}", flush=True)
model.gate._ablate = None

# ── Paired stratified bootstrap on ΔAUROC = ablated - baseline ───────────────
def paired_delta(base_p, abl_p, labels, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    deltas = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        y = labels[idx]
        if len(np.unique(y)) < 2:
            continue
        deltas.append(roc_auc_score(y, abl_p[idx]) - roc_auc_score(y, base_p[idx]))
    d = np.array(deltas)
    return (float(roc_auc_score(labels, abl_p) - roc_auc_score(labels, base_p)),
            float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))

out = {"matched": {}, "novel": {}, "baseline_auroc": {}}
for stratum, labels in (("matched", m_lab), ("novel", n_lab)):
    base_p = probs[stratum]["baseline"]
    out["baseline_auroc"][stratum] = float(roc_auc_score(labels, base_p))
    for k, e in enumerate(EXPERTS):
        delta, lo, hi = paired_delta(base_p, probs[stratum][e], labels,
                                     args.n_boot, seed=args.seed + k)
        sig = "yes" if (lo > 0 or hi < 0) else "no"
        out[stratum][e] = {"delta": delta, "ci95": [lo, hi], "significant": sig}

# ── Report ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 78)
print("B2 per-expert ablation — ΔAUROC (ablated - full) with 95% paired-bootstrap CI")
print("negative Δ = removing expert HURTS; CI excluding 0 = distinguishable")
print("=" * 78)
for stratum in ("matched", "novel"):
    print(f"\n{stratum.upper()}  (full-model AUROC = {out['baseline_auroc'][stratum]:.4f})")
    print(f"  {'expert removed':<18}{'ΔAUROC':>9}  {'95% CI':>20}  {'sig?':>5}")
    for e in EXPERTS:
        r = out[stratum][e]
        lo, hi = r["ci95"]
        print(f"  w/o {e:<14}{r['delta']:>+9.4f}  [{lo:>+.4f}, {hi:>+.4f}]  {r['significant']:>5}")
print("=" * 78)
print("Story to look for: which expert's removal significantly drops MATCHED,")
print("and whether ANY expert is distinguishable on NOVEL (expect: none, given n=184).")

Path("results").mkdir(exist_ok=True)
with open("results/ablation_b2_ci.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved -> results/ablation_b2_ci.json")
