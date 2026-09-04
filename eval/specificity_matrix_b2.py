#!/usr/bin/env python3
"""
specificity_matrix_b2.py — the real Reading-2 control.

Poly-serine passing proves nothing. This scores five populations under the
LOCKED four-expert B2 and applies the two readings from Aditya's protocol §8:

  READING 1 (specificity): the AMP head rejects AMP negatives and does NOT
            reject CPP negatives. If it rejects both, it is responding to
            shared provenance, not to antimicrobial activity.
  READING 2 (non-triviality): training positives score ABOVE random peptides.
            If random >= positives, a high AMP score means "unlike the
            inactives I was trained on", not "antimicrobial", and the AMP term
            is non-binding during generation.

The population that matters is RANDOM-ENVELOPE: random sequence sampled to
match the generation pool's charge / hydrophobic-moment / length envelope.
Uniform random is the easy case; envelope-matched random is the confound,
because the constrained generator maximises exactly those features.

Embeds new sequences into the OVERLAY cache only. Frozen cache SHA-256 is
asserted unchanged.

  PYTHONPATH=amplexus TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=40 numactl --interleave=all \
    python3 specificity_matrix_b2.py --n_random 500
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml

BASE = Path("~/AMP_peptide_testing_model").expanduser()
sys.path.insert(0, str(BASE / "amplexus"))

FROZEN  = BASE / "amplexus" / "data" / "esm2_residue_cache.pt"
OVERLAY = BASE / "amplexus" / "data" / "esm2_residue_cache_generated.pt"
ESM     = "facebook/esm2_t33_650M_UR50D"

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default="amplexus/checkpoints/best_model_b2.pt.LOCKED")
ap.add_argument("--config",     default="amplexus/config.yaml")
ap.add_argument("--train_csv",  default="unified/train.csv")
ap.add_argument("--genpool",    default="results/amr_626_full4expert.csv")
ap.add_argument("--n_random",   type=int, default=500)
ap.add_argument("--n_sample",   type=int, default=500)
ap.add_argument("--mc_passes",  type=int, default=50)
ap.add_argument("--seed",       type=int, default=42)
ap.add_argument("--device",     default="cpu")
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
AA = list("ACDEFGHIKLMNPQRSTVWY")
# Swiss-Prot background frequencies — realistic composition, unlike poly-Ser
BG = np.array([8.25,1.38,5.46,6.72,3.86,7.07,2.27,5.91,5.80,9.65,
               2.41,4.06,4.74,3.93,5.53,6.65,5.36,6.86,1.09,2.92])
BG = BG / BG.sum()

KD = dict(zip("AVLIPFMWGSTCYNQDEKRH",
              [1.8,4.2,3.8,4.5,-1.6,2.8,1.9,-0.9,-0.4,-0.8,
               -0.7,2.5,-1.3,-3.5,-3.5,-3.5,-3.5,-3.9,-4.5,-3.2]))


def charge(s):
    return sum(s.count(x) for x in "KR") + 0.1 * s.count("H") \
           - sum(s.count(x) for x in "DE")


def mu_h(s, angle=100.0):
    """Eisenberg hydrophobic moment, alpha-helical."""
    v = np.array([KD.get(c, 0.0) for c in s])
    th = np.deg2rad(angle) * np.arange(len(s))
    return float(np.hypot((v * np.cos(th)).sum(), (v * np.sin(th)).sum()) / max(len(s), 1))


def rand_seq(n):
    return "".join(rng.choice(AA, size=n, p=BG))


# ── populations ────────────────────────────────────────────────────────────
tr = pd.read_csv(BASE / a.train_csv)
tr["sequence"] = tr.sequence.astype(str).str.upper().str.strip()
pos = tr.loc[tr.amp == 1, "sequence"].tolist()
neg = tr.loc[tr.amp == 0, "sequence"].tolist()
cppneg = tr.loc[tr.cpp == 0, "sequence"].tolist() if "cpp" in tr else []

gp = BASE / a.genpool
gen = []
if gp.exists():
    g = pd.read_csv(gp)
    c = next((x for x in ("sequence", "seq") if x in g.columns), None)
    if c:
        gen = g[c].astype(str).str.upper().str.strip().tolist()
else:
    print(f"[warn] generation pool not found at {gp}; skipping that population")

pos_s = list(rng.choice(pos, min(a.n_sample, len(pos)), replace=False))
cppneg_s = list(rng.choice(cppneg, min(a.n_sample, len(cppneg)), replace=False)) \
           if cppneg else []
gen_s = list(rng.choice(gen, min(a.n_sample, len(gen)), replace=False)) if gen else []

# random, length-matched to training positives
lens = np.array([len(s) for s in pos])
rand_plain = [rand_seq(int(rng.choice(lens))) for _ in range(a.n_random)]

# random, ENVELOPE-matched to the generation pool (the confound)
ref = gen_s if gen_s else pos_s
lo_z = np.percentile([charge(s) for s in ref], 25)
lo_m = np.percentile([mu_h(s) for s in ref], 25)
ref_lens = np.array([len(s) for s in ref])
print(f"[envelope] target charge >= {lo_z:.2f}, mu_H >= {lo_m:.3f}, "
      f"len {ref_lens.min()}–{ref_lens.max()}")

rand_env, tries = [], 0
while len(rand_env) < a.n_random and tries < a.n_random * 4000:
    tries += 1
    s = rand_seq(int(rng.choice(ref_lens)))
    if charge(s) >= lo_z and mu_h(s) >= lo_m:
        rand_env.append(s)
print(f"[envelope] accepted {len(rand_env):,} / {tries:,} draws "
      f"({100*len(rand_env)/max(tries,1):.2f}%)")
if len(rand_env) < 100:
    print("  !! too few accepted — envelope is very restrictive. Interpret "
          "this population cautiously and report the acceptance rate.")

POPS = {
    "train_AMP_positives": pos_s,
    "train_AMP_negatives": neg,
    "train_CPP_negatives": cppneg_s,
    "random_background":   rand_plain,
    "random_envelope":     rand_env,
}
if gen_s:
    POPS["generation_pool"] = gen_s
POPS = {k: v for k, v in POPS.items() if v}

# ── embed anything new into the OVERLAY ────────────────────────────────────
sha_before = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
have = set(torch.load(FROZEN, map_location="cpu").keys())
overlay = torch.load(OVERLAY, map_location="cpu") if OVERLAY.exists() else {}
have |= set(overlay.keys())

todo = sorted({s for v in POPS.values() for s in v} - have)
print(f"\n[embed] {len(todo):,} new sequences")
if todo:
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(ESM)
    esm = AutoModel.from_pretrained(ESM).eval()
    B = 16
    with torch.no_grad():
        for i in range(0, len(todo), B):
            chunk = todo[i:i + B]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      add_special_tokens=True)
            out = esm(**enc).last_hidden_state
            for j, s in enumerate(chunk):
                overlay[s] = out[j, 1:1 + len(s)].to(torch.float16)
            if (i // B) % 20 == 0:
                print(f"   {i+len(chunk):,}/{len(todo):,}", flush=True)
    torch.save(overlay, OVERLAY)
    print(f"[overlay] {len(overlay):,} entries")
assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == sha_before, \
    "FROZEN CACHE MUTATED — revert immediately"
print("[frozen] sha256 unchanged")

# ── score under LOCKED four-expert B2 ──────────────────────────────────────
from amplexus.model import AMPlexus
from amplexus.embeddings import ChemEmbedder
from amplexus.predict import AMPlexusPredictor

cfg = yaml.safe_load(open(BASE / a.config))
model = AMPlexus(use_chem=True, cache_path=str(FROZEN), device=a.device)
ck = torch.load(BASE / a.checkpoint, map_location=a.device)
inc = model.load_state_dict(ck.get("model_state", ck.get("model_state_dict", ck)),
                            strict=False)
miss = [k for k in inc.missing_keys if "esm" not in k.lower()]
if miss or inc.unexpected_keys:
    raise SystemExit(f"[FATAL] state_dict mismatch: {miss[:8]} {list(inc.unexpected_keys)[:8]}")
model.to(a.device)
chem = ChemEmbedder(cfg.get("embeddings", {}).get("chem_model",
                    "DeepChem/ChemBERTa-77M-MLM"), device=a.device)
pred = AMPlexusPredictor(model, None, chem, device=a.device)
print("[load] LOCKED B2, 4 experts confirmed\n")

rep = {}
for name, seqs in POPS.items():
    res = pred.classify(list(seqs), mc_passes=a.mc_passes)
    amp = np.array([r.amp_probability for r in res])
    rep[name] = {"n": len(seqs),
                 "amp_median": float(np.median(amp)),
                 "amp_mean": float(amp.mean()),
                 "amp_q25": float(np.percentile(amp, 25)),
                 "amp_q75": float(np.percentile(amp, 75)),
                 "frac_gt_0.8": float((amp >= 0.8).mean()),
                 "mean_charge": float(np.mean([charge(s) for s in seqs])),
                 "mean_muH": float(np.mean([mu_h(s) for s in seqs]))}
    print(f"  {name:<22} n={len(seqs):>5,}  AMP median={rep[name]['amp_median']:.3f}  "
          f"IQR[{rep[name]['amp_q25']:.3f},{rep[name]['amp_q75']:.3f}]  "
          f"≥0.8: {100*rep[name]['frac_gt_0.8']:5.1f}%  "
          f"Z={rep[name]['mean_charge']:+.2f}")

# ── the two readings ───────────────────────────────────────────────────────
print("\n" + "=" * 74)
p = rep["train_AMP_positives"]["amp_median"]
n = rep["train_AMP_negatives"]["amp_median"]
cn = rep.get("train_CPP_negatives", {}).get("amp_median")
rb = rep["random_background"]["amp_median"]
re_ = rep.get("random_envelope", {}).get("amp_median")

r1 = (n < p - 0.2) and (cn is None or cn > n + 0.2)
print(f"READING 1 (specificity)     : {'PASS' if r1 else 'FAIL'}")
print(f"   AMP-neg {n:.3f} vs positives {p:.3f}"
      + (f" vs CPP-neg {cn:.3f}" if cn is not None else ""))
if not r1:
    print("   -> head may be responding to provenance, not activity")

r2a = p > rb + 0.05
r2b = (re_ is None) or (p > re_ + 0.05)
print(f"READING 2 (non-triviality)  : {'PASS' if (r2a and r2b) else 'FAIL'}")
print(f"   positives {p:.3f} vs random-background {rb:.3f}"
      + (f" vs random-envelope {re_:.3f}" if re_ is not None else ""))
if not r2b:
    print("   -> envelope-matched random scores at/above real AMPs.")
    print("      The AMP term is NON-BINDING on the generation pool. Do not")
    print("      use b2_amp_prob for candidate selection; amPEPpy only.")
print("=" * 74)

rep["readings"] = {"reading1_specificity": bool(r1),
                   "reading2_vs_background": bool(r2a),
                   "reading2_vs_envelope": bool(r2b)}
Path(BASE / "results").mkdir(exist_ok=True)
(BASE / "results" / "specificity_matrix_b2.json").write_text(json.dumps(rep, indent=2))
print(f"\nSaved -> {BASE/'results'/'specificity_matrix_b2.json'}")
