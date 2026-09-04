"""Score a FASTA/CSV with LOCKED B2, all four experts. Imports nothing from score_candidates."""
import argparse, sys, torch
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--infile", type=Path, required=True)
ap.add_argument("--seq_col", default="sequence")
ap.add_argument("--checkpoint", type=Path,
                default=Path("amplexus/checkpoints/best_model_b2.pt.LOCKED"))
ap.add_argument("--residue_cache", type=Path,
                default=Path("amplexus/data/esm2_residue_cache.pt"))
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()

sys.path.insert(0, "amplexus")
from amplexus.model import AMPlexus
from amplexus.embeddings import SequenceEmbedder, ChemEmbedder
from amplexus.predict import AMPlexusPredictor
from amplexus import predict as _pm

print(f"[clean] expert names = {_pm._EXPERT_NAMES_4}", flush=True)
assert len(_pm._EXPERT_NAMES_4) == 4, "expert names already reduced — contaminated import"

if a.infile.suffix.lower() in (".fasta", ".fa"):
    from Bio import SeqIO
    recs = list(SeqIO.parse(str(a.infile), "fasta"))
    ids  = [r.id for r in recs]; seqs = [str(r.seq).upper() for r in recs]
else:
    d = pd.read_csv(a.infile)
    seqs = d[a.seq_col].astype(str).str.upper().tolist()
    ids  = d.iloc[:, 0].astype(str).tolist()

model = AMPlexus(use_chem=True, cache_path=str(a.residue_cache))
model.load_state_dict(torch.load(str(a.checkpoint), map_location=a.device)["model_state"])
model.eval(); model.to(a.device)
pred = AMPlexusPredictor(model, SequenceEmbedder(device=a.device),
                         ChemEmbedder(device=a.device))
print(f"[clean] scoring {len(seqs)} sequences with ALL 4 experts", flush=True)
out = pred.predict(seqs) if hasattr(pred, "predict") else None
if out is None:
    raise SystemExit("adjust: check AMPlexusPredictor's method name")
df = pd.DataFrame(out) if not isinstance(out, pd.DataFrame) else out
df.insert(0, "seq_id", ids); df.insert(1, "sequence", seqs)
df.to_csv(a.out, index=False)
print(df.describe().to_string()); print(f"[clean] -> {a.out}")
