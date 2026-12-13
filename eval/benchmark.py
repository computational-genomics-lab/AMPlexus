#!/usr/bin/env python3
"""
AMPlexus Phase 6 — Benchmarking Script (B2 variant)
Run on your CPU server after Phase 5 / B2 training.

Usage:
    python benchmark.py --config amplexus/config.yaml \
        --checkpoint amplexus/checkpoints/best_model_b2.pt \
        --test_csv unified/test_v3.csv \
        --gabere test_sets/gabere_noble_2017.fasta

B2 changes vs Plan-A benchmark.py:
- Bypasses build_default; constructs AMPlexus directly with cache_path.
- ChemEmbedder loaded separately for the ChemExpert input only.
- predict.py handles the (residues, mask) tuple internally.

Produces:
    results/benchmark_results.json   — all metrics
    results/benchmark_report.txt     — human-readable summary
    results/roc_curves.png           — AUC curves (AMP / CPP / Hemo)
"""

import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    matthews_corrcoef, confusion_matrix,
    precision_score, recall_score
)

# ── local imports ────────────────────────────────────────────────────────────
import sys
# Repo layout: scripts live in eval/ audit/ pipeline/ corpus/; the
# amplexus package is at the repo root, one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from amplexus.model import AMPlexus
from amplexus.embeddings import ChemEmbedder
from amplexus.predict import AMPlexusPredictor
from amplexus.data import PeptideRecordSet
import yaml

# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--config",      default="amplexus/config.yaml")
parser.add_argument("--checkpoint",  required=True, help="Path to best_model_b2.pt")
parser.add_argument("--test_csv",    default="unified/test_v3.csv",
                    help="Internal 40%-split test set (required)")
parser.add_argument("--cpp924",      default=None,
                    help="test_sets/cpp924.csv — external CPP benchmark (optional)")
parser.add_argument("--gabere",      default=None,
                    help="test_sets/gabere_noble_2017.fasta — external AMP benchmark (optional)")
parser.add_argument("--mc_passes",   type=int, default=20,
                    help="Monte-Carlo dropout passes for uncertainty")
parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed",        type=int, default=42,
                    help="Seeds torch and numpy so MC-dropout is reproducible")
parser.add_argument("--cache_path",  default="amplexus/data/esm2_residue_cache.pt",
                    help="B2 per-residue ESM-2 cache (built by build_residue_cache.py)")
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)

cfg = yaml.safe_load(open(args.config))
print(f"\n{'='*60}")
print(f"  AMPlexus Benchmarking — Phase 6 (B2)")
print(f"  Device  : {args.device}")
print(f"  Ckpt    : {args.checkpoint}")
print(f"  Cache   : {args.cache_path}")
print(f"  MC pass : {args.mc_passes}")
print(f"{'='*60}\n")

# ── [1/6] Load model (B2 architecture, cached ESM-2 residues) ────────────────
print("[1/6] Loading model (B2 architecture, cached ESM-2 residues)...")
model = AMPlexus(
    use_chem=True,
    cache_path=args.cache_path,
    device=args.device,
)
ckpt = torch.load(args.checkpoint, map_location=args.device)
state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
missing, unexpected = model.load_state_dict(state, strict=False)
if missing:
    print(f"      WARNING: {len(missing)} missing keys (first 5): {missing[:5]}")
if unexpected:
    print(f"      WARNING: {len(unexpected)} unexpected keys (first 5): {unexpected[:5]}")
model.to(args.device)
model.eval()
n_params = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"      Model loaded — {n_params:,} params ({n_trainable:,} trainable)")
print(f"      Checkpoint epoch: {ckpt.get('epoch', 'unknown')}")
print(f"      Checkpoint val_amp_auroc:     {ckpt.get('val_amp_auroc', 'unknown')}")
print(f"      Checkpoint val_matched_auroc: {ckpt.get('val_matched_auroc', 'unknown')}")
print(f"      Checkpoint val_novel_auroc:   {ckpt.get('val_novel_auroc', 'unknown')}")

# B2 still uses ChemBERTa for the ChemExpert input.
chem_emb = ChemEmbedder(
    model_name=cfg.get("embeddings", {}).get("chem_model", "DeepChem/ChemBERTa-77M-MLM"),
    device=args.device,
    force_fallback=False,
)
# B2: predict.py reads residues from the model's cache; seq_embedder unused.
predictor = AMPlexusPredictor(model, None, chem_emb, device=args.device)
print()

# ── Helper: compute all metrics for one task ──────────────────────────────────
# Per-task decision thresholds. Selected by max-MCC on the validation split
# and reported on test; see results/threshold_calibration_v2.json.
#   amp  0.5  - val-optimal 0.665 but UNSTABLE (bootstrap CI [0.365, 0.700]);
#               test F1 gain 0.004. Default retained.
#   cpp  0.5  - val-optimal 0.425 but UNSTABLE (CI [0.390, 0.840]); test F1
#               FALLS 0.727 -> 0.722 at the val optimum. Default retained.
#   hemo 0.140 - STABLE (CI [0.080, 0.290]). At the 0.5 default this head scores
#               AUROC 0.9643 with F1 0.0000: at 3.8% prevalence, BCE trained
#               without per-task pos_weight predicts negative almost everywhere.
#               The head ranks well; the default cutoff is unusable.
THRESHOLDS = {"amp": 0.5, "cpp": 0.5, "hemolytic": 0.140}


def _task_threshold(task_name):
    key = str(task_name).strip().lower()
    for t, v in THRESHOLDS.items():
        if key.startswith(t) or t in key:
            return v
    return 0.5


def compute_metrics(y_true, y_prob, task_name, threshold=None):
    if threshold is None:
        threshold = _task_threshold(task_name)
    mask = y_true != -1
    yt   = y_true[mask].astype(int)
    yp   = y_prob[mask]
    yh   = (yp >= threshold).astype(int)

    if len(np.unique(yt)) < 2:
        print(f"  WARNING: only one class in {task_name} — skipping AUC")
        return {}

    return {
        "task"     : task_name,
        "n"        : int(mask.sum()),
        "n_pos"    : int(yt.sum()),
        "n_neg"    : int((yt == 0).sum()),
        "auroc"    : float(roc_auc_score(yt, yp)),
        "auprc"    : float(average_precision_score(yt, yp)),
        "f1"       : float(f1_score(yt, yh, zero_division=0)),
        "mcc"      : float(matthews_corrcoef(yt, yh)),
        "precision": float(precision_score(yt, yh, zero_division=0)),
        "recall"   : float(recall_score(yt, yh, zero_division=0)),
        "cm"       : confusion_matrix(yt, yh).tolist(),
    }

# ── Helper: run predictor on a DataFrame ─────────────────────────────────────
def run_on_df(df, label=""):
    print(f"  Running on {len(df):,} sequences {label}...")
    t0 = time.time()
    results = predictor.classify(df["sequence"].tolist())
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s  ({len(df)/elapsed:.0f} seq/s)\n")
    return results

# ── [2/6] Internal test set ───────────────────────────────────────────────────
print("[2/6] Internal test set (40%-identity split)...")
df_test = pd.read_csv(args.test_csv)
print(f"      Loaded {len(df_test):,} sequences")
print(f"      AMP: {(df_test.amp==1).sum()} pos / {(df_test.amp==0).sum()} neg / {(df_test.amp==-1).sum()} masked")
print(f"      CPP: {(df_test.cpp==1).sum()} pos")
print(f"      Hemo: {(df_test.hemolytic==1).sum()} pos / {(df_test.hemolytic==0).sum()} neg\n")

batch_results = run_on_df(df_test, "(internal test set)")

amp_probs  = np.array([r.amp_probability  for r in batch_results])
cpp_probs  = np.array([r.cpp_probability  for r in batch_results])
hemo_probs = np.array([r.hemolytic_probability for r in batch_results])
amp_unc    = np.array([r.amp_uncertainty  for r in batch_results])

y_amp  = df_test["amp"].values
y_cpp  = df_test["cpp"].values
y_hemo = df_test["hemolytic"].values

internal_metrics = {
    "AMP"      : compute_metrics(y_amp,  amp_probs,  "AMP (internal)"),
    "CPP"      : compute_metrics(y_cpp,  cpp_probs,  "CPP (internal)"),
    "Hemolytic": compute_metrics(y_hemo, hemo_probs, "Hemolytic (internal)"),
}

print("  ── Internal Test Results ──────────────────────────────")
for task, m in internal_metrics.items():
    if m:
        print(f"  {task:12s}  AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f}  "
              f"F1={m['f1']:.4f}  MCC={m['mcc']:.4f}  "
              f"n={m['n']:,} ({m['n_pos']} pos)")
print()

# ── [3/6] Uncertainty calibration check ──────────────────────────────────────
print("[3/6] Uncertainty analysis...")
conf_bins = np.linspace(0, 1, 11)
mask_amp  = y_amp != -1
yt_amp    = y_amp[mask_amp]
yp_amp    = amp_probs[mask_amp]
yu_amp    = amp_unc[mask_amp]

hi_conf_mask = yu_amp < 0.10
if hi_conf_mask.sum() > 0:
    hi_conf_acc = ((yp_amp[hi_conf_mask] >= 0.5).astype(int) == yt_amp[hi_conf_mask]).mean()
    print(f"  High-confidence (entropy<0.10): {hi_conf_mask.sum():,} seqs, accuracy={hi_conf_acc:.3f}")

lo_conf_mask = yu_amp > 0.30
if lo_conf_mask.sum() > 0:
    lo_conf_acc = ((yp_amp[lo_conf_mask] >= 0.5).astype(int) == yt_amp[lo_conf_mask]).mean()
    print(f"  Low-confidence  (entropy>0.30): {lo_conf_mask.sum():,} seqs, accuracy={lo_conf_acc:.3f}")

unc_metrics = {
    "mean_uncertainty"      : float(yu_amp.mean()),
    "median_uncertainty"    : float(np.median(yu_amp)),
    "hi_conf_n"             : int(hi_conf_mask.sum()),
    "hi_conf_accuracy"      : float(hi_conf_acc) if hi_conf_mask.sum() > 0 else None,
    "lo_conf_n"             : int(lo_conf_mask.sum()),
    "lo_conf_accuracy"      : float(lo_conf_acc) if lo_conf_mask.sum() > 0 else None,
    "unc_auroc_correlation" : None,
}

correct = ((yp_amp >= 0.5).astype(int) == yt_amp).astype(float)
from scipy.stats import pearsonr
r, p = pearsonr(-yu_amp, correct)
unc_metrics["unc_accuracy_pearsonr"] = float(r)
unc_metrics["unc_accuracy_pvalue"]   = float(p)
print(f"  Uncertainty-accuracy correlation: r={r:.3f}  p={p:.4f}")
print(f"  (Negative r means: higher uncertainty → more errors — this is what you want)\n")

# ── [4/6] Expert gate weight analysis ────────────────────────────────────────
print("[4/6] Expert gate weight analysis...")
gate_keys = ["language", "chem", "physio", "topo"]
gate_data  = {k: [] for k in gate_keys}

for r in batch_results:
    if hasattr(r, "expert_weights") and r.expert_weights:
        for k in gate_keys:
            gate_data[k].append(r.expert_weights.get(k, 0.0))

if any(gate_data[k] for k in gate_keys):
    print("  Mean expert gate weights across all test sequences:")
    for k in gate_keys:
        arr = np.array(gate_data[k])
        print(f"    {k:8s}: mean={arr.mean():.3f}  std={arr.std():.3f}  "
              f"max={arr.max():.3f}  min={arr.min():.3f}")

    amp_pos_idx = np.where(y_amp == 1)[0]
    amp_neg_idx = np.where(y_amp == 0)[0]
    if len(amp_pos_idx) > 0 and len(amp_neg_idx) > 0:
        lang_pos = np.array(gate_data["language"])[amp_pos_idx].mean()
        lang_neg = np.array(gate_data["language"])[amp_neg_idx].mean()
        print(f"\n  LanguageExpert weight: AMP-pos={lang_pos:.3f}  AMP-neg={lang_neg:.3f}")
        if lang_pos > lang_neg:
            print("  ✅ ESM-2 weighted higher for true AMPs — biologically sensible")
        else:
            print("  ⚠ ESM-2 NOT preferentially weighted for AMPs — check LanguageExpert")
print()

# ── [5/6] External benchmarks (optional) ─────────────────────────────────────
external_metrics = {}

# CPP924
if args.cpp924 and Path(args.cpp924).exists():
    print("[5a/6] External CPP benchmark — CPP924...")
    df_cpp924 = pd.read_csv(args.cpp924)
    if "label" not in df_cpp924.columns:
        for col in ["Label", "CPP", "class", "Class"]:
            if col in df_cpp924.columns:
                df_cpp924 = df_cpp924.rename(columns={col: "label"})
                break
    if "sequence" not in df_cpp924.columns:
        for col in ["Sequence", "seq", "Peptide", "peptide"]:
            if col in df_cpp924.columns:
                df_cpp924 = df_cpp924.rename(columns={col: "sequence"})
                break

    cpp_ext_results = run_on_df(df_cpp924, "(CPP924 external)")
    cpp_ext_probs = np.array([r.cpp_probability for r in cpp_ext_results])
    cpp_ext_labels = df_cpp924["label"].values

    external_metrics["CPP924"] = compute_metrics(
        cpp_ext_labels, cpp_ext_probs, "CPP (CPP924 external)")
    m = external_metrics["CPP924"]
    print(f"  CPP924  AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f}  "
          f"F1={m['f1']:.4f}  MCC={m['mcc']:.4f}\n")
    print("  Published refs below are on the FULL CPP924, of which 399/460")
    print("  positives (86.7%) appear in this project's training corpus and")
    print("  plausibly in theirs. NOT comparable to a decontaminated score.")
    print("    MLCPP 2.0 ~0.93 | EnDM-CPP ~0.94  (full benchmark)\n")
else:
    print("[5a/6] CPP924 not provided — skipping external CPP benchmark")
    print("       To download: CPP924 deposit: https://doi.org/10.6084/m9.figshare.25053878.v1 "
          "-O test_sets/cpp924.csv\n")

# Gabere-Noble 2017
if args.gabere and Path(args.gabere).exists():
    print("[5b/6] External AMP benchmark — Gabere-Noble 2017...")
    from Bio import SeqIO
    gab_seqs, gab_labels = [], []
    for rec in SeqIO.parse(args.gabere, "fasta"):
        gab_seqs.append(str(rec.seq))
        label = 1 if "AMP" in rec.description.upper() and "NON" not in rec.description.upper() else 0
        gab_labels.append(label)

    df_gab = pd.DataFrame({"sequence": gab_seqs, "label": gab_labels, "amp": gab_labels})
    gab_results  = run_on_df(df_gab, "(Gabere-Noble external)")
    gab_probs    = np.array([r.amp_probability for r in gab_results])
    gab_labels_a = np.array(gab_labels)

    external_metrics["Gabere-Noble-2017"] = compute_metrics(
        gab_labels_a, gab_probs, "AMP (Gabere-Noble 2017)")
    m = external_metrics["Gabere-Noble-2017"]
    print(f"  Gabere-Noble  AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f}  "
          f"F1={m['f1']:.4f}  MCC={m['mcc']:.4f}\n")
    print("  Reference (deep-AMPpred on this benchmark): AUROC ~0.97")
    print("  Reference (PyAMPA):                         AUROC ~0.94")
else:
    print("[5b/6] Gabere-Noble FASTA not provided — skipping external AMP benchmark")
    print("       Find in supplementary of: doi.org/10.1093/bioinformatics/btx526\n")

# ── [6/6] Reference peptide sanity check ─────────────────────────────────────
print("[6/6] Reference peptide sanity check...")
reference_peptides = [
    ("Magainin II",    "GIGKFLHSAKKFGKAFVGEIMNS",       True,  False, "AMP+CPP, non-hemo"),
    ("Melittin",       "GIGAVLKVLTTGLPALISWIKRKRQQ",     True,  True,  "AMP+CPP, hemolytic"),
    ("Defensin HNP-1", "ACYCRIPACIAGERRYGTCIYQGRLWAFCC", True,  False, "Cys-rich AMP"),
    ("Insulin A-chain","GIVEQCCTSICSLYQLENYCN",           False, False, "Non-AMP control"),
    ("Random low-Z",   "SSSSSSSSSSSSSSSSSSS",             False, False, "Poly-Ser — should be non-AMP"),
]

sanity_pass = 0
sanity_total = len(reference_peptides)
sanity_log = []

for name, seq, exp_amp, exp_hemo, notes in reference_peptides:
    try:
        res = predictor.classify(seq)[0]
    except KeyError as e:
        print(f"  ⚠ SKIP {name} — sequence not in cache: {e}")
        sanity_log.append({"name": name, "seq": seq, "notes": notes,
                           "skipped": "not in cache"})
        continue
    amp_hit  = (res.amp_probability >= 0.5) == exp_amp
    hemo_hit = (res.hemolytic_probability >= 0.140) == exp_hemo
    ok = amp_hit and hemo_hit
    # 0.140 = val max-MCC threshold, 95% CI [0.08, 0.29], STABLE.
    # AMP and CPP remain at 0.5 (their thresholds were UNSTABLE).
    # Source: results/threshold_calibration_v2.json, 2026-08-21.
    if ok: sanity_pass += 1
    status = "✅ PASS" if ok else "❌ FAIL"
    line = (f"  {status} {name:<22s} | AMP={res.amp_probability:.2f} "
            f"(exp={'pos' if exp_amp else 'neg'}) | "
            f"Hemo={res.hemolytic_probability:.2f} (exp={'pos' if exp_hemo else 'neg'}) | "
            f"UQ={res.amp_uncertainty:.2f} | {notes}")
    print(line)
    sanity_log.append({
        "name": name, "seq": seq, "notes": notes,
        "amp_prob": float(res.amp_probability),
        "cpp_prob": float(res.cpp_probability),
        "hemo_prob": float(res.hemolytic_probability),
        "amp_unc": float(res.amp_uncertainty),
        "expert_weights": res.expert_weights if hasattr(res, "expert_weights") else {},
        "pass": ok,
    })

print(f"\n  Sanity check: {sanity_pass}/{sanity_total} passed\n")

# ── Save all results ──────────────────────────────────────────────────────────
all_results = {
    "internal"        : internal_metrics,
    "external"        : external_metrics,
    "uncertainty"     : unc_metrics,
    "sanity_check"    : sanity_log,
    "sanity_pass_rate": f"{sanity_pass}/{sanity_total}",
    "checkpoint_info" : {
        "path": args.checkpoint,
        "epoch": ckpt.get("epoch", "unknown"),
        "val_amp_auroc": ckpt.get("val_amp_auroc", "unknown"),
        "val_matched_auroc": ckpt.get("val_matched_auroc", "unknown"),
        "val_novel_auroc": ckpt.get("val_novel_auroc", "unknown"),
    },
}

out_json = RESULTS_DIR / "benchmark_results.json"
with open(out_json, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"Results saved → {out_json}")

# ── Human-readable report ─────────────────────────────────────────────────────
report_lines = [
    "AMPlexus Phase 6 — Benchmark Report (B2)",
    "=" * 60,
    "",
    f"Checkpoint: {args.checkpoint}",
    f"Epoch: {ckpt.get('epoch', 'unknown')}",
    f"Val AMP AUROC: {ckpt.get('val_amp_auroc', 'unknown')}",
    f"Val matched AUROC: {ckpt.get('val_matched_auroc', 'unknown')}",
    f"Val novel AUROC: {ckpt.get('val_novel_auroc', 'unknown')}",
    "",
    "INTERNAL TEST SET (CD-HIT 40% identity split)",
    "-" * 40,
]
for task, m in internal_metrics.items():
    if m:
        report_lines += [
            f"  {task}",
            f"    AUROC  : {m['auroc']:.4f}",
            f"    AUPRC  : {m['auprc']:.4f}",
            f"    F1     : {m['f1']:.4f}",
            f"    MCC    : {m['mcc']:.4f}",
            f"    Prec   : {m['precision']:.4f}",
            f"    Recall : {m['recall']:.4f}",
            f"    N      : {m['n']:,} ({m['n_pos']} pos / {m['n_neg']} neg)",
            "",
        ]

if external_metrics:
    report_lines += ["", "EXTERNAL BENCHMARKS", "-" * 40]
    for bench, m in external_metrics.items():
        if m:
            report_lines += [
                f"  {bench}",
                f"    AUROC : {m['auroc']:.4f}",
                f"    AUPRC : {m['auprc']:.4f}",
                f"    F1    : {m['f1']:.4f}",
                f"    MCC   : {m['mcc']:.4f}",
                "",
            ]

uq_r = unc_metrics.get('unc_accuracy_pearsonr')
report_lines += [
    "", "UNCERTAINTY CALIBRATION", "-" * 40,
    f"  Mean entropy (AMP head)    : {unc_metrics['mean_uncertainty']:.4f}",
    f"  Hi-conf accuracy (<0.10)   : {unc_metrics.get('hi_conf_accuracy', 'N/A')}",
    f"  Lo-conf accuracy (>0.30)   : {unc_metrics.get('lo_conf_accuracy', 'N/A')}",
    f"  UQ-accuracy Pearson r      : {uq_r:.4f}" if uq_r is not None else "  UQ-accuracy Pearson r      : N/A",
    "",
    f"SANITY CHECK: {sanity_pass}/{sanity_total} reference peptides correctly classified",
]

out_txt = RESULTS_DIR / "benchmark_report.txt"
with open(out_txt, "w") as f:
    f.write("\n".join(report_lines))
print(f"Report saved  → {out_txt}")

# ── Plots ────────────────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {"AMP": "#00c9a7", "CPP": "#7b6cf7", "Hemolytic": "#ff5f57"}
    label_arrs = {"AMP": (y_amp, amp_probs), "CPP": (y_cpp, cpp_probs),
                  "Hemolytic": (y_hemo, hemo_probs)}

    for ax, (task, (yt, yp)) in zip(axes, label_arrs.items()):
        mask = yt != -1
        if mask.sum() > 0 and len(np.unique(yt[mask])) > 1:
            fpr, tpr, _ = roc_curve(yt[mask], yp[mask])
            auc = roc_auc_score(yt[mask], yp[mask])
            ax.plot(fpr, tpr, color=colors[task], lw=2, label=f"AMPlexus B2 (AUC={auc:.3f})")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
            ax.set_title(task, fontweight="bold")
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
            ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
    print(f"ROC curves    → {RESULTS_DIR/'roc_curves.png'}")
    plt.close()

except ImportError:
    print("matplotlib not available — skipping plots")

print("\n✅ Benchmarking complete.\n")
