"""
AMPlexus
========
A four-expert, multi-task framework for antimicrobial-peptide (AMP / non-AMP)
classification with cell-penetrating and haemolytic auxiliary prediction.

It fuses the modelling philosophies of four published systems into one network:
a protein-language branch (deep-AMPpred lineage), a SMILES/chemical branch
(PeptiVerse lineage), an interpretable physicochemical branch (PyAMPA lineage),
and a structural-proxy branch (tAMPer lineage), combined by a learned per-peptide
gate (PlexusGate).

Quick start
-----------
    from amplexus import build_default, AMPlexusPredictor

    model, seq_emb, chem_emb = build_default()   # untrained
    # ... train with amplexus.train.train(...) on experimentally validated data ...
    predictor = AMPlexusPredictor(model, seq_emb, chem_emb)
    print(predictor.classify("GIGKFLHSAKKFGKAFVGEIMNS"))
"""

from .model import AMPlexus, AMPlexusOutput, TASKS, LATENT_DIM
from .embeddings import SequenceEmbedder, ChemEmbedder
from .features import DescriptorEngine
from .predict import AMPlexusPredictor, Prediction
from . import databases, data, train

__version__ = "0.1.0"
__all__ = [
    "AMPlexus", "AMPlexusOutput", "TASKS", "LATENT_DIM",
    "SequenceEmbedder", "ChemEmbedder", "DescriptorEngine",
    "AMPlexusPredictor", "Prediction",
    "databases", "data", "train", "build_default",
]


def build_default(use_chem: bool = True, device: str = "cpu",
                  force_fallback: bool = False,
                  seq_model: str = "facebook/esm2_t6_8M_UR50D",
                  chem_model: str = "DeepChem/ChemBERTa-77M-MLM",
                  finetune_esm2_layers: int = 0):
    """
    Convenience constructor: returns (model, sequence_embedder, chem_embedder).

    force_fallback=True skips the heavy ESM-2/ChemBERTa downloads and uses the
    deterministic hashed-k-mer embedders, which is what lets the demo and CI run
    fully offline.
    seq_model / chem_model: HuggingFace model names passed through to embedders.

    finetune_esm2_layers (Plan A): number of top ESM-2 transformer layers to
    unfreeze inside the model. 0 = fully frozen backbone (original behaviour).
    The model owns its own live ESM-2 (model.esm); the returned seq_emb is
    retained only for the legacy predict path and is unused by training when
    ESM-2 runs live inside the model.
    """
    seq_emb = SequenceEmbedder(model_name=seq_model, device=device, force_fallback=force_fallback)
    chem_emb = ChemEmbedder(model_name=chem_model, device=device, force_fallback=force_fallback) if use_chem else None
    model = AMPlexus(
        use_chem=use_chem,
        esm_model_name=seq_model,
        finetune_esm2_layers=finetune_esm2_layers,
        device=device,
    )
    return model, seq_emb, chem_emb
