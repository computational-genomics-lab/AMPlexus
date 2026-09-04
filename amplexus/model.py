"""
amplexus.model
==============
The AMPlexus network.

Design in one paragraph
-----------------------
Four independent "experts" each turn a peptide into a latent vector, then a
learned gating module (PlexusGate) decides how much to trust each expert *for
this specific peptide* before fusing them. The fused vector feeds three task
heads. The primary head answers the question that matters most -- AMP vs.
non-AMP -- while two auxiliary heads (cell-penetrating, haemolytic) are trained
jointly so the shared trunk is pushed to encode the membrane-interaction physics
that all three properties share.

B2 (per-residue sequence head)
------------------------------
ESM-2 650M is no longer a submodule of AMPlexus. Per-residue [L, 1280]
embeddings are precomputed once by scripts/build_residue_cache.py and stored in
data/esm2_residue_cache.pt. AMPlexus loads the cache at __init__ and
``embed_sequences`` is now a dict lookup + pad. The new LanguageExpert consumes
[B, L, 1280] + a [B, L] mask through a BiGRU + additive attention pool, so the
residue axis that mean-pooling destroyed in Run 4 is now available to a learned
head. ESM-2 stays frozen; only the new head and the existing downstream modules
train.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import PHYSIO_DIM, TOPO_DIM
from .embeddings import SEQ_EMBED_DIM, CHEM_EMBED_DIM

LATENT_DIM = 128
TASKS = ("amp", "cpp", "hemolytic")


class DualGateAttention(nn.Module):
    """
    A compact channel+content attention block. Retained from earlier runs for
    possible reuse but no longer wired into the B2 LanguageExpert.
    """

    def __init__(self, dim: int, squeeze: int = 4) -> None:
        super().__init__()
        hidden = max(dim // squeeze, 8)
        self.channel = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.content = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c_gate = torch.sigmoid(self.channel(x))
        k_gate = torch.tanh(self.content(x))
        return x * c_gate * (1.0 + k_gate)


class LanguageExpert(nn.Module):
    """Per-residue sequence head for B2.

    Consumes [B, L, 1280] ESM-2 residue embeddings + [B, L] mask (1=real, 0=pad).
    Architecture:
      Linear 1280->256 -> BiGRU(256, 128 bidir) -> additive attention pool
      -> Linear 256->latent -> LayerNorm

    The BiGRU and attention pool give the head a learnable view of the residue
    axis that mean-pooling destroyed in Run 4. ESM-2 stays frozen and cached;
    only this head trains.
    """

    def __init__(self, in_dim: int = 1280, hidden: int = 128, latent: int = LATENT_DIM,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.proj_in = nn.Linear(in_dim, 256)
        self.gru = nn.GRU(input_size=256, hidden_size=hidden, num_layers=1,
                          batch_first=True, bidirectional=True)
        self.gru_dropout = nn.Dropout(dropout)
        # additive attention: score each residue position, mask-aware softmax
        self.attn_score = nn.Sequential(
            nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1)
        )
        self.proj_out = nn.Linear(2 * hidden, latent)
        self.norm = nn.LayerNorm(latent)

    def forward(self, residues: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # residues: [B, L, 1280]   mask: [B, L]  1=real, 0=pad
        x = self.proj_in(residues)                          # [B, L, 256]
        h, _ = self.gru(x)                                  # [B, L, 256]
        h = self.gru_dropout(h)
        scores = self.attn_score(h).squeeze(-1)             # [B, L]
        scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=1).unsqueeze(-1)   # [B, L, 1]
        pooled = (h * attn).sum(dim=1)                      # [B, 256]
        out = self.proj_out(pooled)                         # [B, latent]
        return self.norm(out)


class _VectorExpert(nn.Module):
    """Generic MLP expert shared by the Chem, Physio and Topo branches."""

    def __init__(self, in_dim: int, latent: int = LATENT_DIM, width: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(width, latent), nn.GELU(), nn.LayerNorm(latent),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlexusGate(nn.Module):
    """
    Per-sample soft routing across experts.

    Each expert latent is scored by a tiny network; scores are softmaxed across
    experts to give reliability weights, and the experts are combined as a
    weighted sum. The gate weights are returned too, so a caller can inspect which
    expert drove a given prediction (cheap interpretability).
    """

    def __init__(self, n_experts: int, latent: int = LATENT_DIM) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1)
        )
        self.mixer = nn.Sequential(nn.Linear(latent, latent), nn.GELU(), nn.LayerNorm(latent))

    def forward(self, experts: list[torch.Tensor]):
        stacked = torch.stack(experts, dim=1)            # [B, E, latent]
        scores = self.scorer(stacked).squeeze(-1)        # [B, E]
        weights = F.softmax(scores, dim=1)               # [B, E]
        fused = (stacked * weights.unsqueeze(-1)).sum(1)  # [B, latent]
        return self.mixer(fused), weights


@dataclass
class AMPlexusOutput:
    logits: dict           # task -> [B] logit
    gate_weights: torch.Tensor  # [B, E]


class AMPlexus(nn.Module):
    """
    Full multi-expert, multi-task AMP classifier (B2 variant).

    forward() returns one logit per task. Only the 'amp' head is needed for the
    primary AMP/non-AMP decision; the others regularise training and are also
    useful as free auxiliary predictions at inference time.

    B2 design: ESM-2 is no longer a submodule. Per-residue embeddings are
    precomputed once and loaded from cache at __init__.
    """

    def __init__(self, latent: int = LATENT_DIM, dropout: float = 0.3,
                 use_chem: bool = True,
                 cache_path: str = "data/esm2_residue_cache.pt",
                 device: str = "cpu") -> None:
        super().__init__()
        self.use_chem = use_chem
        self.device = device

        # --- B2: load cached per-residue ESM-2 embeddings ---
        # The frozen cache backs the B2 model-of-record and MUST NOT be mutated
        # by downstream generation runs. Generator-derived embeddings live in a
        # separate overlay file (esm2_residue_cache_generated.pt) that sits next
        # to the frozen cache. embed_sequences() consults the frozen cache first
        # and falls through to the overlay on miss. This keeps RESULTS_FROZEN.md
        # numbers reproducible against a stable artifact hash.
        if not os.path.isfile(cache_path):
            raise FileNotFoundError(
                f"B2 requires cached ESM-2 residue embeddings at {cache_path}. "
                f"Run scripts/build_residue_cache.py first."
            )
        self._cache = torch.load(cache_path, map_location="cpu")
        print(f"[B2] loaded residue cache: {len(self._cache):,} sequences from {cache_path}")

        # Overlay: generator-derived embeddings (optional; may not exist yet).
        overlay_path = cache_path.replace(".pt", "_generated.pt")
        if os.path.isfile(overlay_path):
            self._cache_overlay = torch.load(overlay_path, map_location="cpu")
            print(f"[B2] loaded overlay cache: {len(self._cache_overlay):,} "
                  f"sequences from {overlay_path}")
        else:
            self._cache_overlay = {}
        self._overlay_path = overlay_path  # exposed so extenders can write here

        esm_hidden = 1280  # ESM-2 650M

        self.language = LanguageExpert(esm_hidden, hidden=128, latent=latent, dropout=dropout)
        self.physio = _VectorExpert(PHYSIO_DIM, latent)
        self.topo = _VectorExpert(TOPO_DIM, latent)
        self.chem = _VectorExpert(CHEM_EMBED_DIM, latent) if use_chem else None

        n_experts = 4 if use_chem else 3
        self.gate = PlexusGate(n_experts, latent)

        self.trunk = nn.Sequential(
            nn.Linear(latent, latent), nn.GELU(), nn.Dropout(dropout)
        )
        # One small head per task; kept separate so heads can be frozen/finetuned
        # independently when adapting to a new property.
        self.heads = nn.ModuleDict(
            {t: nn.Sequential(nn.Linear(latent, 48), nn.GELU(), nn.Linear(48, 1))
             for t in TASKS}
        )

    def embed_sequences(self, seqs: List[str]):
        """B2: cache lookup + pad. Returns (residues [B,L,1280], mask [B,L]).

        ESM-2 itself is no longer a submodule of AMPlexus -- it was forwarded
        once when building the cache and never again. This method is now an
        O(B) dict lookup followed by padding.
        """
        tensors = []
        for s in seqs:
            key = s.upper().strip()
            if key in self._cache:
                tensors.append(self._cache[key])           # [L_i, 1280] float16
            elif key in self._cache_overlay:
                tensors.append(self._cache_overlay[key])   # [L_i, 1280] float16
            else:
                raise KeyError(
                    f"Sequence not in residue cache or overlay: {key[:30]}..."
                )
        L_max = max(t.shape[0] for t in tensors)
        B = len(tensors)
        out = torch.zeros(B, L_max, 1280, dtype=torch.float32)
        mask = torch.zeros(B, L_max, dtype=torch.float32)
        for i, t in enumerate(tensors):
            L_i = t.shape[0]
            out[i, :L_i] = t.float()                       # cast fp16 -> fp32
            mask[i, :L_i] = 1.0
        return out.to(self.device), mask.to(self.device)

    def forward(self, seq_emb, physio, topo, chem_emb=None) -> AMPlexusOutput:
        # B2: seq_emb is now a tuple (residues [B,L,1280], mask [B,L])
        residues, mask = seq_emb
        experts = [
            self.language(residues, mask),
            self.physio(physio),
            self.topo(topo),
        ]
        if self.use_chem:
            if chem_emb is None:
                raise ValueError("use_chem=True but no chem embedding was provided")
            experts.append(self.chem(chem_emb))

        fused, weights = self.gate(experts)
        h = self.trunk(fused)
        logits = {t: self.heads[t](h).squeeze(-1) for t in TASKS}
        return AMPlexusOutput(logits=logits, gate_weights=weights)

    # -- uncertainty-aware inference ------------------------------------------
    @torch.no_grad()
    def predict_with_uncertainty(self, batch, task: str = "amp", passes: int = 20):
        """
        Monte-Carlo dropout. Keeps dropout active across ``passes`` forward runs
        and reports the mean probability plus the predictive entropy as an
        epistemic-uncertainty signal. Implemented here rather than borrowed so the
        behaviour is fully under our control.
        """
        was_training = self.training
        self.train()  # enable dropout
        probs = []
        for _ in range(passes):
            out = self.forward(**batch)
            probs.append(torch.sigmoid(out.logits[task]))
        self.train(was_training)
        p = torch.stack(probs, dim=0)            # [passes, B]
        mean = p.mean(0)
        eps = 1e-7
        entropy = -(mean * (mean + eps).log() + (1 - mean) * (1 - mean + eps).log())
        return {
            "probability": mean,
            "label": (mean >= 0.5).long(),
            "uncertainty": entropy,
            "std": p.std(0),
        }
