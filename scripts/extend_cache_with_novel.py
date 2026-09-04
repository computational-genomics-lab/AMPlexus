"""Extend an ESM-2 residue-embedding cache with new sequences.

Two modes:

  --input FASTA --cache PATH
      General mode. Embeds every sequence in FASTA that is not already in the
      cache at PATH, and writes the extended dict back to PATH. If PATH does
      not exist yet, it is created (this is how the OVERLAY cache is born).

  --legacy_gabere
      Backwards-compatible with the original script: hardcoded paths for the
      Gabere extension. MUTATES THE FROZEN CACHE. Use only if you know that
      is what you want.

Embedding format matches what amplexus.model.AMPlexus.embed_sequences expects:
  - dict keyed by sequence.upper().strip()
  - values are [L, 1280] float16 tensors (residue embeddings, no CLS/EOS)

Incremental save: the cache is flushed to disk every SAVE_EVERY batches so a
mid-run crash does not throw away hours of embedding work.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from Bio import SeqIO
from transformers import AutoTokenizer, AutoModel


BATCH = 8
MAX_LEN = 64          # peptides only; raise to embed proteins
SAVE_EVERY = 50       # flush cache to disk every N batches
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"


def load_or_init_cache(path: Path) -> dict:
    """Load an existing cache dict, or return {} if the file is absent."""
    if path.exists():
        print(f"[extend] loading existing cache: {path}")
        cache = torch.load(str(path), map_location="cpu")
        print(f"[extend]   existing entries: {len(cache):,}")
        if not isinstance(cache, dict):
            raise TypeError(f"cache at {path} is {type(cache)}, expected dict")
        return cache
    print(f"[extend] cache does not exist yet, will create: {path}")
    return {}


def collect_new_sequences(fasta_files: list[Path], cache: dict) -> list[str]:
    """Return sorted list of sequences in the FASTAs not already cached."""
    new_seqs = set()
    for f in fasta_files:
        if not f.exists():
            print(f"[extend] skip (missing): {f}", file=sys.stderr)
            continue
        for rec in SeqIO.parse(str(f), "fasta"):
            s = str(rec.seq).upper().strip()
            if s and s not in cache:
                new_seqs.add(s)
    return sorted(new_seqs)


def embed_and_extend(cache: dict, new_seqs: list[str], cache_path: Path,
                     max_len: int = MAX_LEN) -> None:
    """Embed new_seqs with ESM-2 650M and update cache in place, flushing
    periodically to cache_path. On crash, whatever was flushed is preserved."""
    if not new_seqs:
        print("[extend] nothing to add; cache already covers all input sequences.")
        return

    print(f"[extend] loading {MODEL_NAME}...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).eval()
    for p in model.parameters():
        p.requires_grad = False

    n_total = len(new_seqs)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n_total, BATCH):
            batch = new_seqs[i:i + BATCH]
            toks = tok(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=max_len)
            out = model(**toks).last_hidden_state       # [B, L, 1280]
            mask = toks["attention_mask"].bool()
            for j, seq in enumerate(batch):
                L = int(mask[j].sum().item())
                # drop CLS at 0 and EOS at L-1; keep residue positions [1, L-1)
                resi = out[j, 1:L - 1].clone().to(torch.float16)
                cache[seq] = resi

            batch_idx = i // BATCH
            if batch_idx % 10 == 0:
                elapsed = time.time() - t0
                done = i + len(batch)
                rate = done / max(elapsed, 1e-6)
                eta = (n_total - done) / max(rate, 1e-6)
                print(f"[extend]   {done:>6}/{n_total}  "
                      f"({rate:.1f} seq/s, ETA {eta/60:.1f} min)")

            # incremental save: preserves work if the process dies mid-run
            if batch_idx > 0 and batch_idx % SAVE_EVERY == 0:
                print(f"[extend]   flushing checkpoint to {cache_path} "
                      f"({len(cache):,} entries)")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(cache, str(cache_path))

    # final save
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[extend] saving final cache to {cache_path}")
    torch.save(cache, str(cache_path))
    size_gb = cache_path.stat().st_size / 1e9
    print(f"[extend]   size: {size_gb:.2f} GB  entries: {len(cache):,}")
    print(f"[extend]   total time: {(time.time() - t0) / 60:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path,
                    help="FASTA of sequences to embed (missing from cache)")
    ap.add_argument("--cache", type=Path,
                    help="Cache PATH to load-and-extend (or create if absent). "
                         "For the overlay pattern, point this at "
                         "esm2_residue_cache_generated.pt, NOT the frozen cache.")
    ap.add_argument("--max_len", type=int, default=MAX_LEN,
                    help=f"Truncate sequences to this length (default {MAX_LEN}, "
                         f"safe for peptides; raise for proteins).")
    ap.add_argument("--legacy_gabere", action="store_true",
                    help="Run in legacy mode with hardcoded Gabere paths. "
                         "MUTATES THE FROZEN CACHE. Use only if you understand "
                         "the reproducibility consequences.")
    args = ap.parse_args()

    if args.legacy_gabere:
        root = Path.home() / "AMP_peptide_testing_model"
        cache_path = root / "amplexus" / "data" / "esm2_residue_cache.pt"
        fasta_files = [root / "data" / "new_amp" / "novel_candidates_uncached.fasta"]
        print("[extend] LEGACY MODE: writing back to FROZEN cache "
              f"{cache_path}. This mutates the model-of-record artifact.",
              file=sys.stderr)
    else:
        if not args.input or not args.cache:
            ap.error("--input and --cache are required unless --legacy_gabere is set")
        cache_path = args.cache
        fasta_files = [args.input]
        if cache_path.name == "esm2_residue_cache.pt":
            print(f"[extend] WARNING: --cache points at the frozen artifact "
                  f"({cache_path}). Overlay convention is to write to "
                  f"esm2_residue_cache_generated.pt instead. Continuing anyway.",
                  file=sys.stderr)

    cache = load_or_init_cache(cache_path)
    new_seqs = collect_new_sequences(fasta_files, cache)
    print(f"[extend] new sequences to embed: {len(new_seqs):,}")
    embed_and_extend(cache, new_seqs, cache_path, max_len=args.max_len)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
