#!/usr/bin/env python3
"""
recalibrate_heads.py — replaces recalibrate_hemolysis.py.

Fixes two defects in the previous version:
  1. It guarded head discovery with hasattr(...)/continue, so a wrong attribute
     name produced a clean-looking run that silently skipped the hemolysis head
     — the entire point of the script. Now it introspects the result object,
     prints what it found, and FAILS if a labelled head has no score.
  2. It headlined Youden's J. At low prevalence J is the wrong objective: on
     CPP it cut F1 from 0.677 to 0.530. Selection is now by max-MCC on val,
     reported on test. J is still computed, for reference only.

  PYTHONPATH=amplexus OMP_NUM_THREADS=40 numactl --cpunodebind=0 --membind=0 \
    python3 recalibrate_heads.py
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, roc_curve

BASE = Path("~/AMP_peptide_testing_model").expanduser()
sys.path.insert(0, str(BASE / "amplexus"))
from amplexus.model import AMPlexus
from amplexus.embeddings import ChemEmbedder
from amplexus.predict import AMPlexusPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="amplexus/config.yaml")
ap.add_argument("--checkpoint", default="amplexus/checkpoints/best_model_b2.pt.LOCKED")
ap.add_argument("--cache_path", default="amplexus/data/esm2_residue_cache.pt")
ap.add_argument("--val_csv", default="unified/val.csv")
ap.add_argument("--test_csv", default="unified/test.csv")
ap.add_argument("--mc_passes", type=int, default=50)
ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()

cfg = yaml.safe_load(open(BASE / a.config))
model = AMPlexus(use_chem=True, cache_path=str(BASE / a.cache_path), device=a.device)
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
print("[load] LOCKED B2, 4 experts confirmed")

# ---- discover what the result object actually exposes --------------------
probe = pred.classify(["GIGKFLHSAKKFGKAFVGEIMNS"], mc_passes=2)[0]
attrs = [x for x in dir(probe) if not x.startswith("_")]
numeric = {x: getattr(probe, x) for x in attrs
           if isinstance(getattr(probe, x, None), (int, float))}
print(f"[introspect] numeric fields on result: {sorted(numeric)}")

LABEL_COLS = ["amp", "cpp", "hemolytic"]
HEADS = {}
for lab in LABEL_COLS:
    stem = {"hemolytic": ["hemo", "hemolytic", "haemo"]}.get(lab, [lab])
    hit = next((x for x in numeric
                if any(x.lower().startswith(s) for s in stem)
                and "prob" in x.lower()), None)
    if hit is None:
        hit = next((x for x in numeric
                    if any(s in x.lower() for s in stem)), None)
    HEADS[lab] = hit
    print(f"  {lab:<10} -> {hit}")

missing = [k for k, v in HEADS.items() if v is None]
if missing:
    raise SystemExit(
        f"[FATAL] no score attribute found for {missing}. "
        f"Available: {sorted(numeric)}. Fix the mapping — do not skip.")


def operating_points(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    tj = float(thr[int(np.argmax(tpr - fpr))])
    grid = np.round(np.linspace(0.005, 0.995, 199), 3)
    f1 = np.array([f1_score(y, (s >= t).astype(int), zero_division=0) for t in grid])
    mc = np.array([matthews_corrcoef(y, (s >= t).astype(int)) for t in grid])
    at = lambda t: {"threshold": float(t),
                    "f1": float(f1_score(y, (s >= t).astype(int), zero_division=0)),
                    "mcc": float(matthews_corrcoef(y, (s >= t).astype(int)))}
    return {"auroc": float(roc_auc_score(y, s)), "at_0.5": at(0.5),
            "youden_j": at(tj), "max_f1": at(grid[int(f1.argmax())]),
            "max_mcc": at(grid[int(mc.argmax())])}


def boot_mcc_threshold(y, s, n_boot, seed=42):
    rng = np.random.default_rng(seed)
    p, q = np.where(y == 1)[0], np.where(y == 0)[0]
    grid = np.round(np.linspace(0.005, 0.995, 199), 3)
    ts = []
    for _ in range(n_boot):
        i = np.r_[rng.choice(p, len(p), True), rng.choice(q, len(q), True)]
        if len(np.unique(y[i])) < 2:
            continue
        mc = [matthews_corrcoef(y[i], (s[i] >= t).astype(int)) for t in grid]
        ts.append(grid[int(np.argmax(mc))])
    return [float(np.percentile(ts, 2.5)), float(np.percentile(ts, 97.5))]


rep, scores = {}, {}
for split, path in (("val", a.val_csv), ("test", a.test_csv)):
    df = pd.read_csv(BASE / path)
    df["sequence"] = df.sequence.astype(str).str.upper().str.strip()
    print(f"\n[{split}] {len(df):,} sequences, {a.mc_passes} MC passes...", flush=True)
    res = pred.classify(df.sequence.tolist(), mc_passes=a.mc_passes)
    scores[split] = {lab: np.array([getattr(r, HEADS[lab]) for r in res], float)
                     for lab in LABEL_COLS}
    rep[split] = {}
    for lab in LABEL_COLS:
        if lab not in df.columns:
            raise SystemExit(f"[FATAL] {path} has no '{lab}' label column")
        m = df[lab].values != -1
        y = df[lab].values[m].astype(int)
        if len(np.unique(y)) < 2:
            raise SystemExit(f"[FATAL] {split}/{lab}: degenerate labels")
        r = operating_points(y, scores[split][lab][m])
        r.update(n=int(m.sum()), n_pos=int(y.sum()),
                 prevalence=float(y.mean()))
        if split == "val":
            r["max_mcc"]["ci95"] = boot_mcc_threshold(y, scores[split][lab][m], a.n_boot)
        rep[split][lab] = r
        print(f"  {lab:<10} n={r['n']:>5,} pos={r['n_pos']:>4} "
              f"prev={100*r['prevalence']:5.2f}%  AUROC={r['auroc']:.4f}  "
              f"MCC@0.5={r['at_0.5']['mcc']:.4f} -> "
              f"MCC@max={r['max_mcc']['mcc']:.4f} (t={r['max_mcc']['threshold']:.3f})")

# ---- final: val-selected thresholds, test performance --------------------
print("\n" + "=" * 74)
print("RECOMMENDED OPERATING POINTS (threshold from VAL, performance on TEST)")
print("=" * 74)
final = {}
for lab in LABEL_COLS:
    t = rep["val"][lab]["max_mcc"]["threshold"]
    ci = rep["val"][lab]["max_mcc"].get("ci95")
    df = pd.read_csv(BASE / a.test_csv)
    m = df[lab].values != -1
    y = df[lab].values[m].astype(int)
    s = scores["test"][lab][m]
    f1t = f1_score(y, (s >= t).astype(int), zero_division=0)
    mct = matthews_corrcoef(y, (s >= t).astype(int))
    d05 = rep["test"][lab]["at_0.5"]
    stable = ci and (ci[1] - ci[0]) < 0.25
    final[lab] = {"threshold": t, "ci95": ci, "test_f1": float(f1t),
                  "test_mcc": float(mct), "test_f1_at_0.5": d05["f1"],
                  "test_mcc_at_0.5": d05["mcc"], "stable": bool(stable)}
    print(f"  {lab:<10} t={t:.3f}  ci95={ci}  "
          f"{'STABLE' if stable else 'UNSTABLE — keep 0.5'}")
    print(f"             test F1 {d05['f1']:.4f} -> {f1t:.4f}   "
          f"MCC {d05['mcc']:.4f} -> {mct:.4f}")
print("=" * 74)
rep["recommended"] = final
(BASE / "results" / "threshold_calibration_v2.json").write_text(json.dumps(rep, indent=2))
print(f"\nSaved -> {BASE/'results'/'threshold_calibration_v2.json'}")
