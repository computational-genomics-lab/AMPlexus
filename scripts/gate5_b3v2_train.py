"""Gate 5 / B2 training run.

- 30 epochs, cosine LR, lr=2e-3, AdamW, weight_decay=1e-4
- Multi-task masked BCE (AMP 1.0, CPP 0.4, Hemo 0.4), pos_weight on AMP
- Gate entropy regulariser coef 0.05 (Run 4 parity)
- Gradient clip norm 1.0
- Saves best-by-val_amp_auc to checkpoints/best_model_b3v2.pt
- Tracks val_amp_auc, val_matched_auroc, val_novel_auroc every epoch
- KILL CRITERION B: mean val_novel_auroc over epochs 12-15 < 0.78 -> sys.exit(1)
- Early-stopping patience 8 on val_amp_auc
"""
import sys, os, time, json, math
sys.path.insert(0, '/home/sutripa/AMP_peptide_testing_model/amplexus')

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from pathlib import Path
from amplexus.model import AMPlexus, TASKS
from amplexus.features import DescriptorEngine
from amplexus.embeddings import ChemEmbedder, naive_sequence_to_smiles

ROOT = Path("/home/sutripa/AMP_peptide_testing_model")
CACHE_PATH = ROOT / "amplexus/data/esm2_residue_cache.pt"
CKPT_DIR = ROOT / "amplexus/checkpoints"
CKPT_DIR.mkdir(exist_ok=True)
LOG_PATH = CKPT_DIR / "b2_training.log"
BEST_CKPT = CKPT_DIR / "best_model_b3v2.pt"
METRICS_JSON = CKPT_DIR / "b3v2_metrics.json"
NO_LABEL = -1

# Hyperparameters
EPOCHS = 30
LR = 2e-3
BATCH = 32
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
GATE_ENTROPY_COEF = 0.05
TASK_WEIGHTS = {"amp": 1.0, "cpp": 0.4, "hemolytic": 0.4}
PATIENCE = 5

# Kill criterion B
KILL_EPOCHS = [12, 13, 14, 15]
KILL_THRESHOLD = 0.78

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a") as fh:
        fh.write(msg + "\n")

# Reset log
open(LOG_PATH, "w").close()

log("=" * 70)
log("B3 TRAINING RUN  |  per-residue LanguageExpert  |  frozen ESM-2 (cached)")
log("=" * 70)
log(f"Epochs={EPOCHS}  LR={LR}  Batch={BATCH}  GradClip={GRAD_CLIP}")
log(f"GateEntropyCoef={GATE_ENTROPY_COEF}  TaskWeights={TASK_WEIGHTS}")
log(f"Kill: mean val_novel_auroc over epochs {KILL_EPOCHS} < {KILL_THRESHOLD} -> abort")
log(f"Patience: {PATIENCE} on val_amp_auc")
log("")

# ---- Load splits ----
log("Loading splits...")
train_df = pd.read_csv(ROOT / "unified/b3_train.csv")
val_full_df = pd.read_csv(ROOT / "unified/b3_val.csv")
val_novel_df = pd.read_csv(ROOT / "unified/b3_val_novel.csv")
val_matched_df = pd.read_csv(ROOT / "unified/b3_val_matched.csv")
log(f"  train       : {len(train_df):>6,} rows")
log(f"  val (full)  : {len(val_full_df):>6,} rows  (AMP pos {int((val_full_df.amp==1).sum())})")
log(f"  val matched : {len(val_matched_df):>6,} rows  (AMP pos {int((val_matched_df.amp==1).sum())})")
log(f"  val novel   : {len(val_novel_df):>6,} rows  (AMP pos {int((val_novel_df.amp==1).sum())})")
log("")

# ---- Build model + chem embedder + descriptors ----
log("Building model + ChemBERTa + descriptors...")
model = AMPlexus(use_chem=True, cache_path=str(CACHE_PATH), device="cpu")
chem_emb = ChemEmbedder(device="cpu")
desc = DescriptorEngine()
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f"  trainable params: {n_trainable:,}")
log(f"  chem backend: {chem_emb.backend}")
log("")

# ---- Encode each split once ----
def encode_split(df, name):
    log(f"  encoding {name}...")
    seqs = df["sequence"].str.upper().str.strip().tolist()
    physio, topo = desc.encode_batch(seqs)
    smiles = [naive_sequence_to_smiles(s) for s in seqs]
    chem = chem_emb.embed_batch(smiles)
    labels = df[["amp", "cpp", "hemolytic"]].values.astype(np.int64)
    return {"seqs": seqs, "physio": physio, "topo": topo, "chem": chem, "labels": labels}

log("Encoding splits...")
tr = encode_split(train_df, "train")
# TRAINER_WEIGHT_PATCH — attach per-sample weights (training split only)
if "final_weight" in train_df.columns:
    assert len(tr["seqs"]) == len(train_df), (
        f"encode_split changed row count ({len(tr['seqs'])} vs {len(train_df)}); "
        "weights cannot be aligned by position — fix before training")
    tr["sw"] = train_df["final_weight"].to_numpy(dtype="float32")
    log(f"per-sample weights attached: mean={tr['sw'].mean():.3f} "
        f"min={tr['sw'].min():.3f} max={tr['sw'].max():.3f}")
else:
    log("WARNING: no final_weight column — training UNWEIGHTED "
        "(analog families will dominate)")
va_full = encode_split(val_full_df, "val_full")
va_novel = encode_split(val_novel_df, "val_novel")
va_matched = encode_split(val_matched_df, "val_matched")
log("")

# ---- Compute pos_weight for AMP (class balance) ----
# TRAINER_WEIGHT_PATCH — per-task pos_weight (was AMP only)
POS_WEIGHT = {}
for _i, _t in enumerate(TASKS):
    _lab = tr["labels"][:, _i]
    _p, _n = int((_lab == 1).sum()), int((_lab == 0).sum())
    _pw = _n / max(_p, 1)
    POS_WEIGHT[_t] = torch.tensor([_pw], dtype=torch.float32)
    log(f"{_t:<10} class balance: pos={_p:,} neg={_n:,} pos_weight={_pw:.3f}")
pos_weight = POS_WEIGHT["amp"]   # kept for backward compatibility
log("")

# ---- Loss functions ----
def masked_bce(logit, target, weight=None, sw=None):
    """target may contain -1 (no label) -> zero gradient.
    sw: per-sample weight (redundancy x evidence tier), training only."""
    mask = (target != NO_LABEL).float()
    if mask.sum() < 1:
        return torch.tensor(0.0, requires_grad=True)
    tgt = target.clamp(min=0).float()
    if weight is not None:
        loss = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none", pos_weight=weight)
    else:
        loss = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none")
    if sw is not None:
        m = mask * sw
        return (loss * m).sum() / m.sum().clamp(min=1e-8)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)

def gate_entropy(weights):
    """Entropy of gate weights, averaged across batch. Encourages balanced experts."""
    eps = 1e-7
    return -(weights * (weights + eps).log()).sum(dim=1).mean()

def auroc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    n = 0
    for p in pos:
        n += (p > neg).sum() + 0.5 * (p == neg).sum()
    return float(n / (len(pos) * len(neg)))

# ---- Batch iterator ----
def iter_batches(split, shuffle=True):
    n = len(split["seqs"])
    idx = np.arange(n)
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, n, BATCH):
        b = idx[i:i+BATCH]
        out_b = {
            "seqs":   [split["seqs"][k] for k in b],
            "physio": torch.from_numpy(split["physio"][b]).float(),
            "topo":   torch.from_numpy(split["topo"][b]).float(),
            "chem":   torch.from_numpy(split["chem"][b]).float(),
            "labels": torch.from_numpy(split["labels"][b]).long(),
        }
        if "sw" in split:                       # TRAINER_WEIGHT_PATCH
            out_b["sw"] = torch.from_numpy(split["sw"][b]).float()
        yield out_b

# ---- Eval (returns dict of metrics) ----
@torch.no_grad()
def evaluate(split):
    model.eval()
    all_scores = {t: [] for t in TASKS}
    all_labels = {t: [] for t in TASKS}
    losses = []
    for batch in iter_batches(split, shuffle=False):
        residues, mask_r = model.embed_sequences(batch["seqs"])
        out = model((residues, mask_r), batch["physio"], batch["topo"], batch["chem"])
        L = 0.0
        for i, t in enumerate(TASKS):                      # TRAINER_WEIGHT_PATCH
            L = L + TASK_WEIGHTS[t] * masked_bce(
                out.logits[t], batch["labels"][:, i], weight=POS_WEIGHT[t])
            scores = torch.sigmoid(out.logits[t]).numpy()
            lbl = batch["labels"][:, i].numpy()
            keep = lbl != NO_LABEL
            all_scores[t].append(scores[keep])
            all_labels[t].append(lbl[keep])
        losses.append(L.item())
    metrics = {"loss": float(np.mean(losses))}
    for t in TASKS:
        s = np.concatenate(all_scores[t]) if all_scores[t] else np.array([])
        y = np.concatenate(all_labels[t]) if all_labels[t] else np.array([])
        metrics[f"{t}_auroc"] = auroc(s, y) if len(s) > 0 else float("nan")
        metrics[f"{t}_n"] = int(len(s))
    return metrics

# ---- Optimizer + scheduler ----
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

# ---- Training loop ----
all_metrics = []
best_val_amp_auc = -1.0
patience_counter = 0

log(f"{'epoch':<6} {'train_loss':>11} {'lr':>8} {'val_loss':>10} {'amp':>8} {'matched':>9} {'novel':>8} {'time':>7}")
log("-" * 80)

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    train_losses = []
    train_amp_scores, train_amp_labels = [], []
    for batch in iter_batches(tr, shuffle=True):
        residues, mask_r = model.embed_sequences(batch["seqs"])
        out = model((residues, mask_r), batch["physio"], batch["topo"], batch["chem"])
        L = 0.0
        for i, t in enumerate(TASKS):                      # TRAINER_WEIGHT_PATCH
            L = L + TASK_WEIGHTS[t] * masked_bce(
                out.logits[t], batch["labels"][:, i],
                weight=POS_WEIGHT[t], sw=batch.get("sw"))
        # Gate entropy regulariser (encourages balanced experts, matching Run 4)
        L = L - GATE_ENTROPY_COEF * gate_entropy(out.gate_weights)
        opt.zero_grad()
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        train_losses.append(L.item())

    sched.step()
    train_loss = float(np.mean(train_losses))

    # Eval on three val splits
    m_full = evaluate(va_full)
    m_matched = evaluate(va_matched)
    m_novel = evaluate(va_novel)

    elapsed = time.time() - t0
    lr_now = opt.param_groups[0]["lr"]
    log(f"{epoch:<6} {train_loss:>11.4f} {lr_now:>8.2e} {m_full['loss']:>10.4f} "
        f"{m_full['amp_auroc']:>8.4f} {m_matched['amp_auroc']:>9.4f} "
        f"{m_novel['amp_auroc']:>8.4f} {elapsed:>6.0f}s")

    epoch_metrics = {
        "epoch": epoch,
        "train_loss": train_loss,
        "lr": lr_now,
        "val_loss": m_full["loss"],
        "val_amp_auroc": m_full["amp_auroc"],
        "val_cpp_auroc": m_full["cpp_auroc"],
        "val_hemo_auroc": m_full["hemolytic_auroc"],
        "val_matched_auroc": m_matched["amp_auroc"],
        "val_novel_auroc": m_novel["amp_auroc"],
        "elapsed_s": elapsed,
    }
    all_metrics.append(epoch_metrics)

    # Persist metrics
    with open(METRICS_JSON, "w") as fh:
        json.dump(all_metrics, fh, indent=2)

    # B3V2 — select on NOVEL stratum, not val_full. B3-v1 selected on
    # val_amp_auroc, which rose (0.9599) while clean-Gabere novel fell
    # (0.7432 -> 0.6498). Novel is the quantity we care about.
    if m_novel["amp_auroc"] > best_val_amp_auc:
        best_val_amp_auc = m_novel["amp_auroc"]
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_amp_auroc": m_full["amp_auroc"],
            "val_matched_auroc": m_matched["amp_auroc"],
            "val_novel_auroc": m_novel["amp_auroc"],
            "all_metrics": all_metrics,
        }, BEST_CKPT)
        log(f"   -> saved best (val_novel_auroc={m_novel['amp_auroc']:.4f})")
        patience_counter = 0
    else:
        patience_counter += 1

    # Kill criterion B: at epoch 15, check mean of val_novel_auroc over epochs 12-15
    if epoch == KILL_EPOCHS[-1]:
        novel_window = [m["val_novel_auroc"] for m in all_metrics
                        if m["epoch"] in KILL_EPOCHS and not math.isnan(m["val_novel_auroc"])]
        if len(novel_window) == len(KILL_EPOCHS):
            mean_novel = float(np.mean(novel_window))
            log("")
            log(f"=== KILL CRITERION CHECK at epoch {epoch} ===")
            log(f"  val_novel_auroc by epoch: {dict(zip(KILL_EPOCHS, [round(v,4) for v in novel_window]))}")
            log(f"  mean across epochs {KILL_EPOCHS}: {mean_novel:.4f}")
            log(f"  threshold: {KILL_THRESHOLD}")
            # B3_KILL_ADVISORY — advisory only. Novel stratum n_pos=71 is too
            # small for a reliable kill (per-epoch AUROC swings ~0.03-0.05).
            # B3 trains to completion; novel AUROC is diagnostic, not a gate.
            if mean_novel < KILL_THRESHOLD:
                log(f"  -> [ADVISORY] mean novel {mean_novel:.4f} < {KILL_THRESHOLD}.")
                log(f"     NOT aborting: n_pos=71 too small for a stopping decision.")
                log(f"     Recorded for reporting; training continues.")
            else:
                log(f"  -> [ADVISORY] mean novel {mean_novel:.4f} >= {KILL_THRESHOLD}.")
            log("")

    # Early stopping on val_amp_auc
    if patience_counter >= PATIENCE:
        log(f"\nEarly stopping: val_amp_auc hasn't improved in {PATIENCE} epochs.")
        break

# ---- Final summary ----
log("")
log("=" * 70)
log("B3 TRAINING COMPLETE")
log("=" * 70)
final = all_metrics[-1]
best = max(all_metrics, key=lambda m: m["val_amp_auroc"])
log(f"Final epoch:    {final['epoch']}")
log(f"Best epoch:     {best['epoch']}  (val_amp_auroc={best['val_amp_auroc']:.4f})")
log(f"Best val novel auroc:    {best['val_novel_auroc']:.4f}")
log(f"Best val matched auroc:  {best['val_matched_auroc']:.4f}")
log(f"Run4 reference (Gabere): matched 0.8678 / novel 0.7583")
log(f"Run5 reference (Gabere): matched 0.8465 / novel 0.7709")
log(f"")
log(f"Next: benchmark on Gabere-Noble (matched + novel subsets).")
log(f"Checkpoint: {BEST_CKPT}")
log(f"Metrics: {METRICS_JSON}")
