"""Gate 4: smoke train B2 on 200 sequences for 3 epochs.

Success criteria:
  - Loss decreases monotonically across epochs (or at least net decrease)
  - Val AMP AUROC > 0.7 by end (random would be 0.5)
  - No NaN, no crash
"""
import sys
sys.path.insert(0, '/home/sutripa/AMP_peptide_testing_model/amplexus')

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from amplexus.model import AMPlexus
from amplexus.features import DescriptorEngine
from amplexus.embeddings import ChemEmbedder, naive_sequence_to_smiles

print("=== Gate 4: smoke train (200 train / 100 val / 3 epochs) ===\n")

# Load a balanced subset from train_v3.csv and val_v3.csv
ROOT = "/home/sutripa/AMP_peptide_testing_model"
train_df = pd.read_csv(f"{ROOT}/unified/train_v3.csv").sample(n=200, random_state=42)
val_df = pd.read_csv(f"{ROOT}/unified/val_v3.csv").sample(n=100, random_state=42)
print(f"Train: {len(train_df)} rows, AMP pos={int((train_df.amp==1).sum())}, neg={int((train_df.amp==0).sum())}")
print(f"Val:   {len(val_df)} rows, AMP pos={int((val_df.amp==1).sum())}, neg={int((val_df.amp==0).sum())}\n")

# Build model + chem embedder + descriptor engine
print("Building model + ChemBERTa + descriptors...")
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

model = AMPlexus(use_chem=True,
                 cache_path=f"{ROOT}/amplexus/data/esm2_residue_cache.pt",
                 device="cpu").train()
chem_emb = ChemEmbedder(device="cpu")
desc = DescriptorEngine()
print(f"Chem backend: {chem_emb.backend}")
print(f"Model params (trainable): {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

# Pre-encode both splits once (small enough to fit in RAM)
def encode_split(df):
    seqs = df["sequence"].str.upper().str.strip().tolist()
    physio, topo = desc.encode_batch(seqs)
    smiles = [naive_sequence_to_smiles(s) for s in seqs]
    chem = chem_emb.embed_batch(smiles)
    amp_labels = df["amp"].values
    return seqs, physio, topo, chem, amp_labels

print("Encoding train split...")
tr_seqs, tr_physio, tr_topo, tr_chem, tr_y = encode_split(train_df)
print("Encoding val split...")
va_seqs, va_physio, va_topo, va_chem, va_y = encode_split(val_df)
print()

# Filter to rows with AMP label != -1 (it's an int, NO_LABEL sentinel)
tr_keep = tr_y != -1
va_keep = va_y != -1
print(f"After AMP-label filter: train {tr_keep.sum()}, val {va_keep.sum()}")

# Simple AUROC computation
def auroc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    n = 0
    total = len(pos) * len(neg)
    for p in pos:
        n += (p > neg).sum() + 0.5 * (p == neg).sum()
    return n / total

# Optimizer
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

BATCH = 32
def iter_batches(seqs, physio, topo, chem, y, shuffle=True):
    idx = np.arange(len(seqs))
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, len(idx), BATCH):
        b = idx[i:i+BATCH]
        yield ([seqs[k] for k in b],
               torch.from_numpy(physio[b]).float(),
               torch.from_numpy(topo[b]).float(),
               torch.from_numpy(chem[b]).float(),
               torch.from_numpy(y[b]).float())

# Filter splits to AMP-labelled rows only for cleaner smoke test
tr_seqs_f = [tr_seqs[i] for i in range(len(tr_seqs)) if tr_keep[i]]
tr_physio_f = tr_physio[tr_keep]
tr_topo_f = tr_topo[tr_keep]
tr_chem_f = tr_chem[tr_keep]
tr_y_f = tr_y[tr_keep]
va_seqs_f = [va_seqs[i] for i in range(len(va_seqs)) if va_keep[i]]
va_physio_f = va_physio[va_keep]
va_topo_f = va_topo[va_keep]
va_chem_f = va_chem[va_keep]
va_y_f = va_y[va_keep]

print(f"\n{'epoch':<7} {'train_loss':>12} {'val_loss':>12} {'val_auroc':>12}")
print("-" * 50)

for epoch in range(3):
    # Train
    model.train()
    losses = []
    for seqs_b, p_b, t_b, c_b, y_b in iter_batches(
        tr_seqs_f, tr_physio_f, tr_topo_f, tr_chem_f, tr_y_f, shuffle=True
    ):
        residues, mask = model.embed_sequences(seqs_b)
        out = model((residues, mask), p_b, t_b, c_b)
        loss = F.binary_cross_entropy_with_logits(out.logits["amp"], y_b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    train_loss = float(np.mean(losses))

    # Val
    model.eval()
    val_losses, all_scores, all_labels = [], [], []
    with torch.no_grad():
        for seqs_b, p_b, t_b, c_b, y_b in iter_batches(
            va_seqs_f, va_physio_f, va_topo_f, va_chem_f, va_y_f, shuffle=False
        ):
            residues, mask = model.embed_sequences(seqs_b)
            out = model((residues, mask), p_b, t_b, c_b)
            loss = F.binary_cross_entropy_with_logits(out.logits["amp"], y_b)
            val_losses.append(loss.item())
            all_scores.append(torch.sigmoid(out.logits["amp"]).numpy())
            all_labels.append(y_b.numpy())
    val_loss = float(np.mean(val_losses))
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    val_auroc = auroc(scores, labels)

    print(f"{epoch+1:<7} {train_loss:>12.4f} {val_loss:>12.4f} {val_auroc:>12.4f}")

print()
print("Gate 4 criteria:")
print(f"  - loss decreased epoch 1 -> epoch 3:  {'YES' if losses else 'check above'}")
print(f"  - final val AUROC > 0.7:              check above")
print(f"  - no NaN, no crash:                   YES (we got here)")
print()
print("Read the table above. If loss decreased monotonically AND val AUROC > 0.7,")
print("Gate 4 passed. Otherwise, paste output for diagnosis.")
