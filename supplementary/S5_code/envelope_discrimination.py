#!/usr/bin/env python3
"""
envelope_discrimination.py — the gate on the next synthesis batch.

B2 gives generation pool 0.835 vs envelope-matched random 0.794. The question
this answers: does amPEPpy do better, and by how much?

Frames it as a discrimination task. If a classifier cannot separate real
candidates from charge/moment-matched random sequence, its score adds nothing
to selection within that envelope, however high the absolute values look.

  AUROC ~0.50  -> no information beyond the biophysical constraints
  AUROC >0.65  -> genuinely informative; safe to use for ranking

Requires the random_envelope sequences from specificity_matrix_b2.py. Re-derives
them with the same seed so they match exactly.

  PYTHONPATH=amplexus OMP_NUM_THREADS=40 python3 envelope_discrimination.py
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
SEED, N = 42, 500
AMPEP_MODEL = BASE / "amPEPpy" / "amPEP.model"

rng = np.random.default_rng(SEED)
AA = list("ACDEFGHIKLMNPQRSTVWY")
BG = np.array([8.25,1.38,5.46,6.72,3.86,7.07,2.27,5.91,5.80,9.65,
               2.41,4.06,4.74,3.93,5.53,6.65,5.36,6.86,1.09,2.92]); BG /= BG.sum()
KD = dict(zip("AVLIPFMWGSTCYNQDEKRH",
              [1.8,4.2,3.8,4.5,-1.6,2.8,1.9,-0.9,-0.4,-0.8,
               -0.7,2.5,-1.3,-3.5,-3.5,-3.5,-3.5,-3.9,-4.5,-3.2]))

charge = lambda s: sum(s.count(x) for x in "KR")+0.1*s.count("H")-sum(s.count(x) for x in "DE")
def mu_h(s, angle=100.0):
    v = np.array([KD.get(c,0.) for c in s]); th = np.deg2rad(angle)*np.arange(len(s))
    return float(np.hypot((v*np.cos(th)).sum(),(v*np.sin(th)).sum())/max(len(s),1))

# ---- reproduce the exact populations from specificity_matrix_b2.py -------
tr = pd.read_csv(BASE/"unified"/"train.csv")
tr["sequence"] = tr.sequence.astype(str).str.upper().str.strip()
pos = tr.loc[tr.amp==1,"sequence"].tolist()
neg = tr.loc[tr.amp==0,"sequence"].tolist()
cppneg = tr.loc[tr.cpp==0,"sequence"].tolist() if "cpp" in tr else []
g = pd.read_csv(BASE/"results"/"amr_626_full4expert.csv")
gcol = next(x for x in ("sequence","seq") if x in g.columns)
gen = g[gcol].astype(str).str.upper().str.strip().tolist()

_ = list(rng.choice(pos, min(N,len(pos)), replace=False))          # pos_s
_ = list(rng.choice(cppneg, min(N,len(cppneg)), replace=False)) if cppneg else []
gen_s = list(rng.choice(gen, min(N,len(gen)), replace=False))
lens = np.array([len(s) for s in pos])
_ = [ "".join(rng.choice(AA,size=int(rng.choice(lens)),p=BG)) for _ in range(N) ]
ref = gen_s
lo_z = np.percentile([charge(s) for s in ref],25); lo_m = np.percentile([mu_h(s) for s in ref],25)
ref_lens = np.array([len(s) for s in ref])
env, tries = [], 0
while len(env) < N and tries < N*4000:
    tries += 1
    s = "".join(rng.choice(AA,size=int(rng.choice(ref_lens)),p=BG))
    if charge(s) >= lo_z and mu_h(s) >= lo_m: env.append(s)
print(f"[repro] envelope {len(env)} seqs, acceptance {100*len(env)/tries:.2f}% "
      f"(expect 0.22%) — if this differs, the seed drifted; stop.")

# ---- amPEPpy on both populations ----------------------------------------
if not AMPEP_MODEL.exists():
    sys.exit(f"missing {AMPEP_MODEL} — amPEPpy requires an explicit -m model path")
work = BASE/"results"/"_envdisc"; work.mkdir(parents=True, exist_ok=True)

def ampep(seqs, tag):
    fa = work/f"{tag}.fa"
    with open(fa,"w") as f:
        for i,s in enumerate(seqs): f.write(f">{tag}_{i}\n{s}\n")
    out = work/f"{tag}.tsv"
    subprocess.run(["ampep","predict","-m",str(AMPEP_MODEL),
                    "-i",str(fa),"-o",str(out),"--seed",str(SEED)], check=True)
    d = pd.read_csv(out, sep="\t")
    col = next((c for c in d.columns if "prob" in c.lower()), d.columns[-1])
    v = pd.to_numeric(d[col], errors="coerce").values
    if np.isnan(v).all():
        sys.exit(f"[FATAL] all-null ampep_prob for {tag} — model path or parse wrong")
    return v

print("[ampep] scoring generation pool ..."); a_gen = ampep(gen_s,"genpool")
print("[ampep] scoring random envelope ..."); a_env = ampep(env,"randenv")

# ---- B2 scores from the matrix run --------------------------------------
sm = json.loads((BASE/"results"/"specificity_matrix_b2.json").read_text())
b2_gen_med, b2_env_med = sm["generation_pool"]["amp_median"], sm["random_envelope"]["amp_median"]

# ---- discrimination -------------------------------------------------------
from sklearn.metrics import roc_auc_score
y = np.r_[np.ones(len(a_gen)), np.zeros(len(a_env))]

def boot_auroc(y, s, n=2000, seed=SEED):
    r = np.random.default_rng(seed); p, q = np.where(y==1)[0], np.where(y==0)[0]; out=[]
    for _ in range(n):
        i = np.r_[r.choice(p,len(p),True), r.choice(q,len(q),True)]
        if len(np.unique(y[i]))>1: out.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(out,2.5)), float(np.percentile(out,97.5))

rep = {"b2_median_gen": b2_gen_med, "b2_median_env": b2_env_med,
       "ampep_median_gen": float(np.median(a_gen)),
       "ampep_median_env": float(np.median(a_env))}
au = roc_auc_score(y, np.r_[a_gen, a_env]); lo, hi = boot_auroc(y, np.r_[a_gen, a_env])
rep["ampep_auroc_gen_vs_env"] = {"auroc": float(au), "ci95": [lo, hi]}

print("\n" + "="*72)
print("CAN THE CLASSIFIER SEPARATE REAL CANDIDATES FROM ENVELOPE-MATCHED RANDOM?")
print("="*72)
print(f"  B2 amp_prob   median  gen {b2_gen_med:.3f}  vs  env {b2_env_med:.3f}   "
      f"(gap {b2_gen_med-b2_env_med:+.3f})")
print(f"  amPEPpy       median  gen {np.median(a_gen):.3f}  vs  env "
      f"{np.median(a_env):.3f}   (gap {np.median(a_gen)-np.median(a_env):+.3f})")
print(f"\n  amPEPpy AUROC (gen vs env) = {au:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
verdict = ("INFORMATIVE — safe to rank on" if lo > 0.65 else
           "WEAK — usable only with caution" if lo > 0.55 else
           "NON-INFORMATIVE — adds nothing beyond the biophysical constraints")
print(f"  verdict: {verdict}")
if lo <= 0.55:
    print("\n  Neither classifier discriminates within the envelope. Candidate")
    print("  selection is then driven entirely by the generator prior and the")
    print("  physicochemical filters. Say that in the methods and do not claim")
    print("  model-based selection for the synthesis batch.")
print("="*72)
rep["verdict"] = verdict
(BASE/"results"/"envelope_discrimination.json").write_text(json.dumps(rep, indent=2))
print(f"\nSaved -> {BASE/'results'/'envelope_discrimination.json'}")
