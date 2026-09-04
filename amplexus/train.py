"""
amplexus.train
==============
Multi-task training loop for AMPlexus.

Loss = weighted sum of per-task masked BCE. The AMP task carries the largest
weight (it is the deliverable); CPP and haemolysis act as auxiliary signals. The
mask ensures records lacking a given label contribute zero gradient to that task.

Fixes applied (v2):
  1. Gate entropy regularisation added — prevents PlexusGate collapsing onto
     PhysioExpert. Coefficient 0.01 keeps ESM-2 (LanguageExpert) contributing.
  2. evaluate() uses .cpu() before .numpy() on all tensors — safe on GPU too.
  3. Gate weights logged every epoch so collapse is immediately visible.
  4. Checkpoint saved to disk inside train() — no longer relies on calling
     script to do it. Key used: "model_state" (matches benchmark.py loader).
  5. Gate collapse early-warning: prints a warning if lang weight < 0.10 by
     epoch 5, so you can catch the problem without waiting 60 epochs.
"""

from __future__ import annotations

import os
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import AMPlexus, TASKS

# ── Task loss weights ────────────────────────────────────────────────────────
TASK_WEIGHTS = {"amp": 1.0, "cpp": 0.4, "hemolytic": 0.4}

# ── Gate entropy regularisation ──────────────────────────────────────────────
# Prevents PlexusGate from routing all weight to one expert (PhysioExpert
# collapse observed in Phase 5 run). 0.01 is a safe default; increase to
# 0.05 if lang weight is still < 0.10 after epoch 3.
GATE_ENTROPY_COEFF = 0.01

# ── Checkpoint path (relative to working directory) ──────────────────────────
DEFAULT_CKPT_DIR = Path("checkpoints")
DEFAULT_CKPT_PATH = DEFAULT_CKPT_DIR / "best_model.pt"
DEFAULT_LOG_CSV   = DEFAULT_CKPT_DIR / "training_log.csv"


@dataclass
class TrainConfig:
    epochs: int          = 60
    lr: float            = 2e-3
    weight_decay: float  = 1e-4
    device: str          = "cpu"
    grad_clip: float     = 5.0
    patience: int        = 8        # early-stop patience on val AMP-AUC
    task_weights: dict   = field(default_factory=lambda: dict(TASK_WEIGHTS))
    esm2_lr: float       = 5e-5
    gate_entropy_coeff: float = GATE_ENTROPY_COEFF
    ckpt_path: str       = str(DEFAULT_CKPT_PATH)
    log_csv: str         = str(DEFAULT_LOG_CSV)


# ── Loss helpers ─────────────────────────────────────────────────────────────

def masked_bce(logits: torch.Tensor,
               target: torch.Tensor,
               mask:   torch.Tensor) -> torch.Tensor:
    """BCE loss ignoring positions where mask == 0 (unknown label = -1)."""
    per   = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    denom = mask.sum().clamp(min=1.0)
    return (per * mask).sum() / denom


def _binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U). No sklearn dependency."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order          = scores.argsort()
    ranks          = np.empty_like(order, dtype=np.float64)
    ranks[order]   = np.arange(1, len(scores) + 1)
    auc = (ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (
        len(pos) * len(neg)
    )
    return float(auc)


# ── Evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: AMPlexus, loader, device: str = "cpu") -> dict:
    """
    Returns per-task AUC and accuracy, plus mean gate weights across the
    validation set so gate collapse is visible in the training log.
    """
    model.eval()
    bucket      = {t: ([], []) for t in TASKS}   # task -> (scores, labels)
    all_gates   = []                               # gate weight vectors

    for batch, labels, mask in loader:
        seqs   = batch["seq"]
        physio = batch["physio"].to(device)
        topo   = batch["topo"].to(device)
        chem   = batch["chem_emb"].to(device) if "chem_emb" in batch else None
        seq_emb = model.embed_sequences(seqs)   # under @torch.no_grad already
        out     = model(seq_emb, physio, topo, chem)

        # ── gate weights — CPU-safe ──────────────────────────────────────────
        all_gates.append(out.gate_weights.cpu().numpy())

        for i, t in enumerate(TASKS):
            # FIX: both keep and labels moved to cpu() before .numpy()
            keep = mask[:, i].cpu().bool()
            if keep.any():
                keep_np = keep.numpy()
                s = torch.sigmoid(out.logits[t]).cpu().numpy()[keep_np]
                y = labels[:, i].cpu().numpy()[keep_np]
                bucket[t][0].append(s)
                bucket[t][1].append(y)

    metrics = {}
    for t in TASKS:
        if bucket[t][0]:
            s    = np.concatenate(bucket[t][0])
            y    = np.concatenate(bucket[t][1])
            pred = (s >= 0.5).astype(int)
            metrics[f"{t}_auc"] = _binary_auc(s, y)
            metrics[f"{t}_acc"] = float((pred == y).mean())

    # ── gate weight means across val set ────────────────────────────────────
    if all_gates:
        gate_mean = np.concatenate(all_gates, axis=0).mean(axis=0)
        # Expert order must match PlexusGate: lang, physio, topo[, chem]
        expert_names = ["lang", "physio", "topo", "chem"][: len(gate_mean)]
        for name, w in zip(expert_names, gate_mean):
            metrics[f"gate_{name}"] = float(w)

    return metrics


# ── Training loop ─────────────────────────────────────────────────────────────

def train(model: AMPlexus,
          train_loader,
          val_loader,
          cfg: TrainConfig,
          save_checkpoint: bool = True) -> dict:
    """
    Trains AMPlexus with:
      • Masked multi-task BCE (AMP=1.0, CPP=0.4, hemolytic=0.4)
      • Gate entropy regularisation (coefficient cfg.gate_entropy_coeff)
        Prevents PhysioExpert gate collapse seen in Phase 5 run.
      • Cosine LR schedule with early stopping on val AMP AUC
      • Checkpoint auto-saved to cfg.ckpt_path (key: "model_state")
      • CSV log written to cfg.log_csv every epoch

    Gate collapse warning:
      If gate_lang < 0.10 by epoch 5, a prominent warning is printed.
      Increase cfg.gate_entropy_coeff to 0.05 and retrain.
    """
    device = cfg.device
    model.to(device)

    opt   = torch.optim.AdamW(model.parameters(),
                              lr=cfg.lr,
                              weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    best_auc, best_state, stale = -1.0, None, 0
    history = []

    # ── CSV log header ───────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.ckpt_path).parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(cfg.log_csv)
    csv_header_written = False

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running     = 0.0
        gate_accum  = []   # collect gate weights across batches for logging

        for batch, labels, mask in train_loader:
            batch  = {k: v.to(device) for k, v in batch.items()}
            labels = labels.to(device)
            mask   = mask.to(device)

            out = model(**batch)

            # ── Task loss ────────────────────────────────────────────────────
            loss = sum(
                cfg.task_weights[t] * masked_bce(
                    out.logits[t], labels[:, i], mask[:, i]
                )
                for i, t in enumerate(TASKS)
            )

            # ── Gate entropy regularisation ──────────────────────────────────
            # H(gate) = -sum(w * log(w)).  Maximising entropy = uniform gates.
            # Subtracting it from the loss pushes gate toward diversity.
            gate_entropy = -(
                out.gate_weights * (out.gate_weights + 1e-8).log()
            ).sum(-1).mean()
            loss = loss - cfg.gate_entropy_coeff * gate_entropy

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            running += loss.item()
            gate_accum.append(out.gate_weights.detach().cpu().numpy())

        sched.step()

        # ── Validation ───────────────────────────────────────────────────────
        val      = evaluate(model, val_loader, device)
        amp_auc  = val.get("amp_auc", float("nan"))

        # ── Train-side gate mean ─────────────────────────────────────────────
        train_gate_mean = np.concatenate(gate_accum, axis=0).mean(axis=0)
        expert_names    = ["lang", "physio", "topo", "chem"][: len(train_gate_mean)]
        gate_str        = "  ".join(
            f"{n}={w:.3f}" for n, w in zip(expert_names, train_gate_mean)
        )

        epoch_loss = running / max(len(train_loader), 1)
        row = {
            "epoch":   epoch,
            "loss":    epoch_loss,
            **val,
            **{f"train_gate_{n}": float(w)
               for n, w in zip(expert_names, train_gate_mean)},
        }
        history.append(row)

        # ── Console output ───────────────────────────────────────────────────
        print(
            f"epoch {epoch:02d}/{cfg.epochs} | loss {epoch_loss:.4f} "
            f"| AMP auc {amp_auc:.3f} "
            f"| CPP auc {val.get('cpp_auc', float('nan')):.3f} "
            f"| Hemo auc {val.get('hemolytic_auc', float('nan')):.3f} "
            f"| gate [ {gate_str} ]"
        )

        # ── Gate collapse early-warning ──────────────────────────────────────
        lang_w = train_gate_mean[0] if len(train_gate_mean) > 0 else 1.0
        if epoch == 5 and lang_w < 0.10:
            print(
                "\n⚠️  GATE COLLAPSE WARNING — epoch 5: lang gate weight "
                f"= {lang_w:.4f} (<0.10).\n"
                "   ESM-2 is being ignored. Increase cfg.gate_entropy_coeff "
                "to 0.05 and retrain.\n"
            )

        # ── CSV logging ──────────────────────────────────────────────────────
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not csv_header_written:
                writer.writeheader()
                csv_header_written = True
            writer.writerow(row)

        # ── Checkpoint (best val AMP AUC) ────────────────────────────────────
        if amp_auc > best_auc:
            best_auc  = amp_auc
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            stale = 0

            if save_checkpoint:
                torch.save(
                    {
                        "model_state":   best_state,   # key matches benchmark.py
                        "best_amp_auc":  best_auc,
                        "epoch":         epoch,
                        "gate_entropy_coeff": cfg.gate_entropy_coeff,
                    },
                    cfg.ckpt_path,
                )
                print(f"  ✓ New best AMP AUC: {best_auc:.4f} — saved to {cfg.ckpt_path}")
        else:
            stale += 1
            if stale >= cfg.patience:
                print(
                    f"Early stop at epoch {epoch} "
                    f"(best val AMP AUC = {best_auc:.4f}, "
                    f"patience = {cfg.patience})"
                )
                break

    # ── Restore best weights into model in-place ─────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)

    return {"best_amp_auc": best_auc, "history": history}
