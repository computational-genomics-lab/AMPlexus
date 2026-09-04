"""Load LOCKED B2 with ALL FOUR experts. No gate patching."""
import sys, torch
from pathlib import Path

def load_b2_full(checkpoint, residue_cache, device="cpu"):
    sys.path.insert(0, "amplexus")
    from amplexus.model import AMPlexus
    from amplexus.embeddings import SequenceEmbedder, ChemEmbedder
    from amplexus.predict import AMPlexusPredictor
    print(f"[b2-full] loading {Path(checkpoint).name} (4 experts)", flush=True)
    model = AMPlexus(use_chem=True, cache_path=str(residue_cache))
    ckpt = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval(); model.to(device)
    return AMPlexusPredictor(model, SequenceEmbedder(device=device),
                             ChemEmbedder(device=device))
