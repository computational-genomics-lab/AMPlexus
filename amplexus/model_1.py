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
that all three properties share. Multi-task coupling like this is what lets the
non-AMP decision benefit from CPP and haemolysis labels even at inference time,
when only the AMP head is read out.

The four experts deliberately mirror the strengths of the literature models this
project integrates:

* LanguageExpert  -- ESM-2 embeddings through a learned MLP
                     (the deep-AMPpred lineage),
* ChemExpert      -- SMILES embeddings for non-canonical chemistry
                     (the PeptiVerse lineage),
* PhysioExpert    -- interpretable physicochemical descriptors
                     (the PyAMPA lineage),
* TopoExpert      -- structural / helical proxies
                     (the tAMPer lineage).

The attention block (DualGateAttention) and the fusion module (PlexusGate) are
written from scratch for this project rather than reusing CBAM or a plain
concat-MLP, which keeps the implementation distinct.

Plan A (live ESM-2 fine-tuning)
-------------------------------
ESM-2 is now a *registered submodule* of AMPlexus, not an external precompute
step. Its lower layers stay frozen; the top ``finetune_esm2_layers`` transformer
layers carry gradients. ``embed_sequences`` runs the live forward and returns a
grad-connected pooled tensor, which is fed into ``forward`` exactly as the old
precomputed ``seq_emb`` tensor was -- so ``forward`` and the inference path are
unchanged.
"""

from __future__ import annotations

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
    A compact channel+content attention block used inside the LanguageExpert.

    Unlike CBAM (which stacks separate channel- and spatial-attention sub-modules),
    this fuses a squeeze-excitation style channel gate with a learned content gate
    in a single pass and combines them multiplicatively. Operates on [B, C]
    feature vectors.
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
    """ESM-2 pooled embedding (H-dim) -> learned projection -> latent.

    The embedder mean-pools ESM-2 to one vector per peptide, so there is no
    residue axis to convolve over; this branch is an MLP with a *trainable*
    projection (gradients reach it, unlike the former frozen random map).
    """

    def __init__(self, in_dim: int = 1280, latent: int = LATENT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, latent), nn.GELU(), nn.LayerNorm(latent),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)            # x: [B, in_dim]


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
    Full multi-expert, multi-task AMP classifier.

    forward() returns one logit per task. Only the 'amp' head is needed for the
    primary AMP/non-AMP decision; the others regularise training and are also
    useful as free auxiliary predictions at inference time.

    ESM-2 is a registered submodule (``self.esm``); its top
    ``finetune_esm2_layers`` transformer layers are trainable, the rest frozen.
    """

    def __init__(self, latent: int = LATENT_DIM, dropout: float = 0.3,
                 use_chem: bool = True,
                 esm_model_name: str = "facebook/esm2_t33_650M_UR50D",
                 finetune_esm2_layers: int = 0,
                 device: str = "cpu") -> None:
        super().__init__()
        self.use_chem = use_chem
        self.device = device
        self.finetune_esm2_layers = finetune_esm2_layers

        # --- live ESM-2 submodule (Plan A) ---
        from transformers import AutoModel, AutoTokenizer
        self._esm_tok = AutoTokenizer.from_pretrained(esm_model_name)
        self.esm = AutoModel.from_pretrained(esm_model_name)
        n_layers = len(self.esm.encoder.layer)
        assert n_layers == 33, f"expected 650M (33 layers), got {n_layers}"
        # freeze everything, then unfreeze the top-N transformer layers
        for p in self.esm.parameters():
            p.requires_grad = False
        if finetune_esm2_layers > 0:
            for p in self.esm.encoder.layer[-finetune_esm2_layers:].parameters():
                p.requires_grad = True
        esm_hidden = self.esm.config.hidden_size   # 1280 for 650M

        self.language = LanguageExpert(esm_hidden, latent)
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

    def embed_sequences(self, seqs: List[str]) -> torch.Tensor:
        """Live ESM-2 forward. Top-N layers carry gradients; lower layers frozen.

        Returns mean-pooled [B, hidden] with a graph back to the trainable layers,
        so this tensor can be fed into ``forward`` exactly where the old
        precomputed ``seq_emb`` went. No ``torch.no_grad()`` here -- gradients must
        reach the unfrozen ESM-2 layers.
        """
        toks = self._esm_tok(list(seqs), return_tensors="pt",
                             padding=True, truncation=True, max_length=60)
        toks = {k: v.to(self.device) for k, v in toks.items()}
        out = self.esm(**toks).last_hidden_state            # [B, L, H]
        mask = toks["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)  # [B, H]
        return pooled

    def forward(self, seq_emb, physio, topo, chem_emb=None) -> AMPlexusOutput:
        experts = [
            self.language(seq_emb),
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
            "uncertainty": entropy,             # 0 (certain) .. ln(2)~0.693 (max)
            "std": p.std(0),
        }
