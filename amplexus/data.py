"""
amplexus.data
=============
Turns raw (sequence, labels) rows into model-ready tensors and batches.

The PeptideRecordSet pre-computes the descriptor blocks and the (possibly heavy)
embeddings once, caches them in memory, and serves them as tensors. Labels are
stored per-task with a mask so a record that only has an AMP label (and no CPP /
haemolysis annotation) still contributes to the AMP loss without polluting the
auxiliary losses.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .features import DescriptorEngine
from .embeddings import SequenceEmbedder, ChemEmbedder, naive_sequence_to_smiles
from .model import TASKS

# Sentinel for "this task has no label for this record".
NO_LABEL = -1


class PeptideRecordSet(Dataset):
    """
    rows: iterable of (sequence, amp, cpp, hemolytic). Any label may be NO_LABEL.
    smiles: optional parallel list; when omitted a linear-peptide SMILES is built
            from the sequence so the ChemExpert always has something to chew on.
    """

    def __init__(
        self,
        rows: Sequence[tuple],
        seq_embedder: SequenceEmbedder,
        chem_embedder: Optional[ChemEmbedder],
        descriptor_engine: Optional[DescriptorEngine] = None,
        smiles: Optional[Sequence[str]] = None,
        batch_embed: int = 64,
    ) -> None:
        self.rows = list(rows)
        self.engine = descriptor_engine or DescriptorEngine()
        self.use_chem = chem_embedder is not None

        seqs = [r[0] for r in self.rows]
        self.labels = np.array([[r[1], r[2], r[3]] for r in self.rows], dtype=np.int64)

        # descriptor blocks
        self.physio, self.topo = self.engine.encode_batch(seqs)

        # sequence embeddings (batched to bound memory)
        # sequence strings retained for live ESM-2 forward (Plan A: ESM-2 fine-tuned in model)
        self.seqs = seqs
        # NOTE: seq embeddings are NO LONGER precomputed here; ESM-2 runs live in the model

        # chem embeddings
        if self.use_chem:
            smi = list(smiles) if smiles is not None else [naive_sequence_to_smiles(s) for s in seqs]
            self.chem_emb = self._embed_in_chunks(chem_embedder.embed_batch, smi, batch_embed)
        else:
            self.chem_emb = None

    @staticmethod
    def _embed_in_chunks(fn, items, chunk):
        out = []
        for i in range(0, len(items), chunk):
            out.append(fn(items[i : i + chunk]))
        return np.concatenate(out, axis=0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        item = {
            "seq": self.seqs[idx],   # raw string; tokenized + embedded live in model.forward
            "physio": torch.from_numpy(self.physio[idx]),
            "topo": torch.from_numpy(self.topo[idx]),
            "labels": torch.from_numpy(self.labels[idx]),
        }
        if self.use_chem:
            item["chem_emb"] = torch.from_numpy(self.chem_emb[idx])
        return item


def collate(batch):
    """Stack a list of records into a model-ready dict + label/mask tensors."""
    out = {
        "seq": [b["seq"] for b in batch],   # list[str]; model tokenizes the batch
        "physio": torch.stack([b["physio"] for b in batch]),
        "topo": torch.stack([b["topo"] for b in batch]),
    }
    if "chem_emb" in batch[0]:
        out["chem_emb"] = torch.stack([b["chem_emb"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])           # [B, 3]
    mask = (labels != NO_LABEL).float()
    labels = labels.clamp(min=0).float()
    return out, labels, mask


def make_loader(dataset: PeptideRecordSet, batch_size: int = 32,
                shuffle: bool = True) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def split_rows(rows, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 0):
    """Simple random split. For publication use a CD-HIT identity-based split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    n_test = int(len(rows) * test_frac)
    n_val = int(len(rows) * val_frac)
    test = [rows[i] for i in idx[:n_test]]
    val = [rows[i] for i in idx[n_test : n_test + n_val]]
    train = [rows[i] for i in idx[n_test + n_val :]]
    return train, val, test
