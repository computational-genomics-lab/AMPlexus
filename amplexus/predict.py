"""
amplexus.predict
================
High-level inference wrapper. Hides feature extraction, embedding, batching and
Monte-Carlo dropout behind a single ``AMPlexusPredictor.classify`` call.

B2 note: model.embed_sequences now returns a tuple (residues, mask). The tuple
is stored directly as batch["seq_emb"] and unpacked inside model.forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from .features import DescriptorEngine
from .embeddings import SequenceEmbedder, ChemEmbedder, naive_sequence_to_smiles
from .model import AMPlexus, TASKS


@dataclass
class Prediction:
    sequence: str
    is_amp: bool
    amp_probability: float
    amp_uncertainty: float          # predictive entropy from MC-dropout
    cpp_probability: float
    hemolytic_probability: float
    expert_weights: dict            # expert name -> contribution for this peptide
    verdict: str                    # human-readable summary


_EXPERT_NAMES_4 = ("language", "physio", "topo", "chem")
_EXPERT_NAMES_3 = ("language", "physio", "topo")


class AMPlexusPredictor:
    def __init__(self, model: AMPlexus, seq_embedder: Optional[SequenceEmbedder],
                 chem_embedder: Optional[ChemEmbedder], device: str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.seq_embedder = seq_embedder   # B2: unused (cache lives inside model); accept None
        self.chem_embedder = chem_embedder
        self.engine = DescriptorEngine()
        self.device = device
        self.expert_names = _EXPERT_NAMES_4 if model.use_chem else _EXPERT_NAMES_3

    def _build_batch(self, sequences: Sequence[str], smiles: Optional[Sequence[str]]):
        physio, topo = self.engine.encode_batch(sequences)
        # B2: model.embed_sequences returns (residues [B,L,1280], mask [B,L])
        # already placed on model device by the cache lookup. Do NOT call .to()
        # on a tuple.
        with torch.no_grad():
            seq_emb = self.model.embed_sequences(list(sequences))
        batch = {
            "seq_emb": seq_emb,
            "physio": torch.tensor(physio, device=self.device),
            "topo": torch.tensor(topo, device=self.device),
        }
        if self.model.use_chem:
            smi = list(smiles) if smiles is not None else [naive_sequence_to_smiles(s) for s in sequences]
            chem_emb = self.chem_embedder.embed_batch(smi)
            batch["chem_emb"] = torch.tensor(chem_emb, device=self.device)
        return batch

    def classify(self, sequences: Sequence[str], smiles: Optional[Sequence[str]] = None,
                 mc_passes: int = 20) -> list[Prediction]:
        if isinstance(sequences, str):
            sequences = [sequences]
        batch = self._build_batch(sequences, smiles)

        # uncertainty-aware AMP read-out
        unc = self.model.predict_with_uncertainty(batch, task="amp", passes=mc_passes)

        # single clean forward for the auxiliary probabilities + gate weights
        with torch.no_grad():
            out = self.model(**batch)
            cpp_p = torch.sigmoid(out.logits["cpp"]).cpu()
            hemo_p = torch.sigmoid(out.logits["hemolytic"]).cpu()
            gates = out.gate_weights.cpu()

        results = []
        for i, seq in enumerate(sequences):
            amp_p = float(unc["probability"][i])
            ent = float(unc["uncertainty"][i])
            is_amp = bool(unc["label"][i])
            weights = {name: round(float(gates[i, j]), 3)
                       for j, name in enumerate(self.expert_names)}
            results.append(Prediction(
                sequence=seq,
                is_amp=is_amp,
                amp_probability=round(amp_p, 4),
                amp_uncertainty=round(ent, 4),
                cpp_probability=round(float(cpp_p[i]), 4),
                hemolytic_probability=round(float(hemo_p[i]), 4),
                expert_weights=weights,
                verdict=_verdict(is_amp, amp_p, ent,
                                 float(cpp_p[i]), float(hemo_p[i])),
            ))
        return results


def _verdict(is_amp, amp_p, ent, cpp_p, hemo_p) -> str:
    conf = "low-confidence" if ent > 0.4 else ("moderate" if ent > 0.1 else "high-confidence")
    head = "AMP" if is_amp else "non-AMP"
    msg = f"{head} ({conf}, p={amp_p:.2f})"
    if is_amp:
        flags = []
        flags.append("cell-penetrating" if cpp_p >= 0.5 else "low CPP")
        flags.append("HAEMOLYTIC risk" if hemo_p >= 0.5 else "likely non-haemolytic")
        msg += " | " + ", ".join(flags)
    return msg
