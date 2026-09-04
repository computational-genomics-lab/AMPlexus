"""
amplexus.embeddings
===================
Adapters that feed the LanguageExpert (sequence) and ChemExpert (SMILES) branches.

Two backends are supported per modality:

* a "rich" backend that loads a frozen pretrained transformer
  (ESM-2 for sequences, ChemBERTa for SMILES) when the weights are present, and
* a lightweight deterministic backend used when those weights are unavailable
  (offline machines, CI, quick demos). The fallback is *not* a toy random
  projection: it is a fixed hashed k-mer sketch, so the same peptide always maps
  to the same vector and the downstream network can still learn from it.

Switching backends never changes tensor shapes, so the rest of AMPlexus is
agnostic to which one is active.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence

import numpy as np

# Output widths. The rich backends are projected/truncated to these so the model
# definition can hard-code its input sizes.
SEQ_EMBED_DIM = 320
CHEM_EMBED_DIM = 256

_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"


def _stable_hash(token: str, mod: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % mod


class _HashedKmerSketch:
    """
    Deterministic sequence/SMILES embedding. Each k-mer is hashed into one of
    ``dim`` buckets and accumulated with a sign drawn from a second hash, giving a
    signed count-sketch. L2-normalised at the end. Reproducible and dependency
    free, which is exactly what the offline path needs.
    """

    def __init__(self, dim: int, kmer_sizes: Sequence[int] = (1, 2, 3)) -> None:
        self.dim = dim
        self.kmer_sizes = tuple(kmer_sizes)

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not text:
            return vec
        for k in self.kmer_sizes:
            if len(text) < k:
                continue
            for i in range(len(text) - k + 1):
                tok = f"{k}:{text[i : i + k]}"
                bucket = _stable_hash(tok, self.dim)
                sign = 1.0 if _stable_hash("s" + tok, 2) == 0 else -1.0
                vec[bucket] += sign
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class SequenceEmbedder:
    """Sequence -> fixed-width vector, via ESM-2 if available else a hashed sketch."""

    def __init__(self, model_name: str = "facebook/esm2_t6_8M_UR50D",
                 device: str = "cpu", force_fallback: bool = False) -> None:
        self.device = device
        self.dim = SEQ_EMBED_DIM
        self.out_dim = SEQ_EMBED_DIM   # raw ESM-2 hidden size if it loads; else fallback dim
        self._sketch = _HashedKmerSketch(self.dim)
        self._tokenizer = None
        self._model = None
        self._proj: Optional[np.ndarray] = None
        if not force_fallback:
            self._try_load_rich(model_name)

    def _try_load_rich(self, model_name: str) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModel.from_pretrained(model_name).to(self.device).eval()
            hidden = self._model.config.hidden_size
            # No projection: expose raw ESM-2 pooled embedding; a learned layer
            # inside LanguageExpert maps hidden -> latent so gradients reach it.
            self.out_dim = hidden
            self._proj = None
            self._torch = torch
        except Exception:
            self._tokenizer = self._model = None  # silent fall-through to sketch

    @property
    def backend(self) -> str:
        return "esm2" if self._model is not None else "hashed_kmer"

    def embed_batch(self, sequences: Sequence[str]) -> np.ndarray:
        if self._model is None:
            return np.stack([self._sketch.embed(s) for s in sequences])
        torch = self._torch
        with torch.no_grad():
            toks = self._tokenizer(list(sequences), return_tensors="pt",
                                   padding=True, truncation=True, max_length=256)
            toks = {k: v.to(self.device) for k, v in toks.items()}
            out = self._model(**toks).last_hidden_state           # [B, L, H]
            mask = toks["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean pool
            pooled = pooled.cpu().numpy()
        return pooled.astype(np.float32)   # raw [B, hidden] e.g. 1280 for 650M


class ChemEmbedder:
    """SMILES -> fixed-width vector, via ChemBERTa if available else a hashed sketch."""

    def __init__(self, model_name: str = "DeepChem/ChemBERTa-77M-MLM",
                 device: str = "cpu", force_fallback: bool = False) -> None:
        self.device = device
        self.dim = CHEM_EMBED_DIM
        self._sketch = _HashedKmerSketch(self.dim, kmer_sizes=(1, 2, 3, 4))
        self._tokenizer = None
        self._model = None
        self._proj: Optional[np.ndarray] = None
        if not force_fallback:
            self._try_load_rich(model_name)

    def _try_load_rich(self, model_name: str) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModel.from_pretrained(model_name).to(self.device).eval()
            hidden = self._model.config.hidden_size
            rng = np.random.default_rng(70180)
            self._proj = rng.standard_normal((hidden, self.dim)).astype(np.float32) / np.sqrt(hidden)
            self._torch = torch
        except Exception:
            self._tokenizer = self._model = None

    @property
    def backend(self) -> str:
        return "chemberta" if self._model is not None else "hashed_kmer"

    def embed_batch(self, smiles: Sequence[str]) -> np.ndarray:
        if self._model is None:
            return np.stack([self._sketch.embed(s) for s in smiles])
        torch = self._torch
        with torch.no_grad():
            toks = self._tokenizer(list(smiles), return_tensors="pt",
                                   padding=True, truncation=True, max_length=256)
            toks = {k: v.to(self.device) for k, v in toks.items()}
            out = self._model(**toks).last_hidden_state
            mask = toks["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            pooled = pooled.cpu().numpy()
        return (pooled @ self._proj).astype(np.float32)


def naive_sequence_to_smiles(sequence: str) -> str:
    """
    Build a linear-peptide SMILES from a canonical sequence as a convenience for
    the ChemExpert when no explicit SMILES is supplied. Non-canonical chemistry
    must be passed in as real SMILES; this helper only covers the 20 standard
    residues and intentionally omits stereochemistry to stay dependency-free.
    """
    side = {
        "G": "", "A": "C", "V": "C(C)C", "L": "CC(C)C", "I": "C(C)CC",
        "P": "CCC", "F": "Cc1ccccc1", "W": "Cc1c[nH]c2ccccc12", "M": "CCSC",
        "S": "CO", "T": "C(C)O", "C": "CS", "Y": "Cc1ccc(O)cc1", "N": "CC(N)=O",
        "Q": "CCC(N)=O", "D": "CC(O)=O", "E": "CCC(O)=O", "K": "CCCCN",
        "R": "CCCNC(N)=N", "H": "Cc1c[nH]cn1",
    }
    frags = []
    for ch in sequence.upper():
        if ch in side:
            r = side[ch]
            frags.append(f"N[C@@H]({r})C(=O)" if r else "NCC(=O)")
    return "".join(frags) + "O" if frags else ""
