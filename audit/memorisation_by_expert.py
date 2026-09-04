#!/usr/bin/env python3
"""
memorisation_by_expert.py — is +0.0623 memorisation, or are leaked positives
just easier peptides?

Leaked Gabere positives are the canonical, heavily-replicated AMPs. They may be
more cationic and more clearly amphipathic than the obscure entries, in which
case the leaked-vs-clean AUROC gap measures peptide difficulty, not recall of
training sequences.

Two things distinguish them:

  PART A  Covariate balance. If leaked and clean positives match on charge,
          hydrophobic moment and length, the difficulty explanation loses most
          of its force before any model is run.

  PART B  Per-expert localisation. Re-measure delta(leaked - clean) with each
          expert dropped from the gate. Memorisation stored in per-residue
          sequence representations should COLLAPSE without LanguageExpert.
          Intrinsic difficulty should SURVIVE every ablation, because
          PhysioExpert reads charge and moment directly.

Inference only. LOCKED checkpoint. ~1.5 h for 5 conditions.

  nohup bash -c '
  PYTHONPATH=amplexus TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=40 numactl --interleave=all python3 memorisation_by_expert.py' \
    > results/memorisation_by_expert.log 2>&1 &
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, yaml
from sklearn.metrics import roc_auc_score

BASE = Path("~/AMP_peptide_testing_model").expanduser()
sys.path.insert(0, str(BASE / "amplexus"))
from amplexus.model import AMPlexus
from amplexus.embeddings import ChemEmbedder
from amplexus.predict import AMPlexusPredictor

EXPERTS = ("language", "physio", "topo", "chem")
N_BOOT, MC, SEED = 2000, 50, 42
KD = dict(zip("AVLIPFMWGSTCYNQDEKRH",
              [1.8,4.2,3.8,4.5,-1.6,2.8,1.9,-0.9,-0.4,-0.8,
               -0.7,2.5,-1.3,-3.5,-3.5,-3.5,-3.5,-3.9,-4.5,-3.2]))
charge = lambda s: sum(s.count(x) for x in "KR")+0.1*s.count("H")-sum(s.count(x) for x in "DE")
def mu_h(s, ang=100.0):
    v=np.array([KD.get(c,0.) for c in s]); t=np.deg2rad(ang)*np.arange(len(s))
    return float(np.hypot((v*np.cos(t)).sum(),(v*np.sin(t)).sum())/max(len(s),1))


def fa(p):
    out,h,c=[],None,[]
    for l in open(p):
        l=l.strip()
        if l.startswith(">"):
            if h is not None and c: out.append((h,"".join(c)))
            h,c=l[1:],[]
        elif l: c.append(l.upper())
    if h is not None and c: out.append((h,"".join(c)))
    return out


matched = fa(BASE/"test_sets"/"gabere_clean_matched_unified_pool.fasta")
leaked  = [s.strip().upper() for s in
           open(BASE/"test_sets"/"gabere_leaked_exact.txt") if s.strip()]
neg       = [s for h,s in matched if "AMP=0" in h.upper()]
pos_clean = [s for h,s in matched if "AMP=1" in h.upper()]
print(f"neg {len(neg):,}  clean+ {len(pos_clean):,}  leaked+ {len(leaked):,}\n")

# ── PART A: covariate balance ──────────────────────────────────────────────
print("="*74)
print("PART A — are leaked positives biophysically different from clean ones?")
print("="*74)
from scipy.stats import mannwhitneyu, ks_2samp
covA = {}
for name, f in (("length", len), ("net_charge", charge), ("mu_H", mu_h),
                ("charge_density", lambda s: charge(s)/len(s))):
    a = np.array([f(s) for s in leaked], float)
    b = np.array([f(s) for s in pos_clean], float)
    u = mannwhitneyu(a, b, alternative="two-sided")
    d = (a.mean()-b.mean())/np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)   # Cohen's d
    covA[name] = {"leaked_mean": float(a.mean()), "clean_mean": float(b.mean()),
                  "cohens_d": float(d), "mwu_p": float(u.pvalue),
                  "ks_D": float(ks_2samp(a,b).statistic)}
    flag = "  <-- CONFOUND" if abs(d) > 0.3 else ""
    print(f"  {name:<16} leaked {a.mean():>7.3f}  clean {b.mean():>7.3f}  "
          f"d={d:+.3f}  p={u.pvalue:.2e}{flag}")
print("\n  |d| < 0.3 on all covariates => the difficulty explanation is weak.")

# ── model with ablatable gate ──────────────────────────────────────────────
cfg = yaml.safe_load(open(BASE/"amplexus"/"config.yaml"))
model = AMPlexus(use_chem=True,
                 cache_path=str(BASE/"amplexus"/"data"/"esm2_residue_cache.pt"),
                 device="cpu")
ck = torch.load(BASE/"amplexus"/"checkpoints"/"best_model_b2.pt.LOCKED",
                map_location="cpu")
inc = model.load_state_dict(ck.get("model_state", ck.get("model_state_dict", ck)),
                            strict=False)
bad = [k for k in inc.missing_keys if "esm" not in k.lower()]
if bad or inc.unexpected_keys:
    raise SystemExit(f"[FATAL] state_dict mismatch: {bad[:8]} {list(inc.unexpected_keys)[:8]}")
model.to("cpu")

def install(m, n_full=4):
    g = m.gate; g._ablate = None
    def fwd(experts):
        ab = g._ablate
        keep = [i for i in range(len(experts)) if i != ab] if ab is not None \
               else list(range(len(experts)))
        st = torch.stack([experts[i] for i in keep], dim=1)
        w = F.softmax(g.scorer(st).squeeze(-1), dim=1)
        out = g.mixer((st*w.unsqueeze(-1)).sum(1))
        full = torch.zeros(st.shape[0], n_full, device=w.device, dtype=w.dtype)
        for c,i in enumerate(keep): full[:,i] = w[:,c]
        return out, full
    g.forward = fwd
install(model)

pred = AMPlexusPredictor(model, None,
        ChemEmbedder(cfg.get("embeddings",{}).get("chem_model",
                     "DeepChem/ChemBERTa-77M-MLM"), device="cpu"), device="cpu")
print("\n[load] LOCKED B2, 4 experts confirmed")

# ── PART B: memorisation delta per condition ───────────────────────────────
def score(S):
    torch.manual_seed(SEED)
    return np.array([r.amp_probability for r in pred.classify(list(S), mc_passes=MC)])

print("\n" + "="*74)
print("PART B — does the memorisation gap survive removing each expert?")
print("="*74)
rep = {"covariates": covA, "conditions": {}}
conds = [("baseline", None)] + [(e,i) for i,e in enumerate(EXPERTS)]
for name, idx in conds:
    model.gate._ablate = idx
    s_neg, s_cl, s_lk = score(neg), score(pos_clean), score(leaked)
    np.savez(BASE/'results'/f'memscores_{name}.npz', neg=s_neg, cl=s_cl, lk=s_lk)
    au = lambda sp: roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(s_neg))],
                                  np.r_[sp, s_neg])
    a_lk, a_cl = au(s_lk), au(s_cl)
    r = np.random.default_rng(SEED); d = []
    for _ in range(N_BOOT):
        jn = r.choice(len(s_neg), len(s_neg), True)
        f = lambda sp, j: roc_auc_score(
            np.r_[np.ones(len(j)), np.zeros(len(jn))], np.r_[sp[j], s_neg[jn]])
        d.append(f(s_lk, r.choice(len(s_lk), len(s_lk), True))
                 - f(s_cl, r.choice(len(s_cl), len(s_cl), True)))
    lo, hi = np.percentile(d, [2.5, 97.5])
    rep["conditions"][name] = {"auroc_leaked": float(a_lk), "auroc_clean": float(a_cl),
                               "delta": float(a_lk-a_cl), "ci95": [float(lo), float(hi)],
                               "significant": bool(lo > 0)}
    tag = "w/o "+name if idx is not None else "full model"
    print(f"  {tag:<16} leaked {a_lk:.4f}  clean {a_cl:.4f}  "
          f"delta {a_lk-a_cl:+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
          f"{'MEM' if lo>0 else 'ns '}", flush=True)
model.gate._ablate = None

b = rep["conditions"]["baseline"]["delta"]
print("\n  Memorisation gap remaining after removing each expert "
      f"(baseline {b:+.4f}):")
for e in EXPERTS:
    frac = rep["conditions"][e]["delta"]/b if b else float("nan")
    print(f"    w/o {e:<10} {rep['conditions'][e]['delta']:+.4f}  "
          f"({100*frac:5.1f}% of baseline)")
print("\n  Gap collapses without LanguageExpert -> memorisation localises to the")
print("  per-residue sequence head. Gap survives every ablation -> the effect is")
print("  peptide difficulty, and the contamination section needs rewording.")
print("="*74)

(BASE/"results"/"memorisation_by_expert.json").write_text(json.dumps(rep, indent=2))
print(f"\nSaved -> {BASE/'results'/'memorisation_by_expert.json'}")
