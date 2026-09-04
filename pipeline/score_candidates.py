#!/usr/bin/env python3
"""
score_candidates.py - Stage 2 + Stage 3 of the AMR candidate pipeline.

Reads the FASTA from constrained_generator.py, applies novelty enforcement
via CD-HIT-2D 40% against the training AMP pool, then scores survivors
through two INDEPENDENT validators:

  1. AMPlexus B2 with LanguageExpert routed OUT (~0.83 oracle-gated config
     from the ablation study). Legitimate because these candidates are
     novel by construction - we know the regime.
  2. amPEPpy (Lawrence 2021) - external Random Forest AMP classifier.
     Independent training data, independent algorithm. Provides the
     "different from AMPlexus" second vote.

Outputs:
  - <out_prefix>_all_scored.csv:  every CD-HIT survivor with both scores
  - <out_prefix>_top20.csv:       composite-ranked top 20 for synthesis
  - <out_prefix>_consensus.csv:   subset where BOTH validators agree AMP-positive

PeptiVerse is intentionally NOT integrated here - it runs as a separate
post-pass on the top20 list (different env, different network requirements).

Usage:
  PYTHONPATH=amplexus TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \\
  python3 score_candidates.py \\
      --candidates results/generated_candidates.fasta \\
      --train_fasta AMP_positives/processed/all_amp_positives_dedup90.fasta \\
      --checkpoint amplexus/checkpoints/best_model_b2.pt.LOCKED \\
      --residue_cache amplexus/data/esm2_residue_cache.pt \\
      --out_prefix results/amr_candidates
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO


# ---------------------------------------------------------------------------
# Stage 2: CD-HIT 40% novelty enforcement
# ---------------------------------------------------------------------------

def run_cdhit2d_novelty(candidates_fa: Path, train_fa: Path,
                        out_fa: Path, threads: int = 20) -> set:
    """Run cd-hit-2d at 40% identity.

    -i  = the reference pool (training AMPs)
    -i2 = the query set (our candidates)
    -o  = candidates in -i2 that have NO >=40% neighbor in -i

    Returns the set of survivor sequences (those with no training homolog).
    """
    out_fa.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "cd-hit-2d",
        "-i",  str(train_fa),
        "-i2", str(candidates_fa),
        "-o",  str(out_fa),
        "-c",  "0.40",
        "-n",  "2",
        "-M",  "8000",
        "-T",  str(threads),
        "-d",  "0",
    ]
    print(f"[novelty] running cd-hit-2d (40% identity vs {train_fa.name})...",
          flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"cd-hit-2d failed with exit {res.returncode}")
    print(f"[novelty] cd-hit-2d done in {time.time()-t0:.1f}s")

    survivors = set()
    for rec in SeqIO.parse(str(out_fa), "fasta"):
        survivors.add(str(rec.seq).upper().strip())
    return survivors


# ---------------------------------------------------------------------------
# Stage 3a: AMPlexus B2 scoring with LanguageExpert routed out
# ---------------------------------------------------------------------------

def load_b2_full(checkpoint: Path, residue_cache: Path,
                 device: str = "cpu"):
    """Load LOCKED B2 with ALL FOUR experts. No gate patching.

    NOTE 2026-08-18: replaces load_b2_with_lang_routed_out(), which
    monkeypatched PlexusGate.forward to drop the LanguageExpert. All
    generation-track scores produced before this date used that
    three-expert variant. See RESULTS_FROZEN.md.
    """
    sys.path.insert(0, "amplexus")
    from amplexus.model import AMPlexus
    from amplexus.embeddings import SequenceEmbedder, ChemEmbedder
    from amplexus.predict import AMPlexusPredictor
    from amplexus import predict as _pm
    assert len(_pm._EXPERT_NAMES_4) == 4, "expert names reduced - contaminated import"
    print(f"[b2] loading LOCKED checkpoint: {checkpoint.name} (4 experts)", flush=True)
    model = AMPlexus(use_chem=True, cache_path=str(residue_cache))
    ckpt = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.to(device)
    return AMPlexusPredictor(model, SequenceEmbedder(device=device),
                             ChemEmbedder(device=device))


def score_with_b2(predictor, sequences: list) -> pd.DataFrame:
    """Score sequences via the language-routed-out B2 predictor."""
    print(f"[b2] scoring {len(sequences)} sequences (4 experts)...",
          flush=True)
    t0 = time.time()
    results = predictor.classify(sequences)
    print(f"[b2] done in {time.time()-t0:.1f}s", flush=True)
    return pd.DataFrame({
        "sequence":      sequences,
        "b2_amp_prob":   [r.amp_probability for r in results],
        "b2_hemo_prob":  [getattr(r, "hemolytic_probability",
                                  getattr(r, "hemo_probability", float("nan")))
                          for r in results],
        "b2_cpp_prob":   [getattr(r, "cpp_probability", float("nan"))
                          for r in results],
        "b2_amp_unc":    [getattr(r, "amp_uncertainty", float("nan"))
                          for r in results],
    })


# ---------------------------------------------------------------------------
# Stage 3b: amPEPpy external classifier
# ---------------------------------------------------------------------------

def score_with_ampeppy(sequences: list, tmp_fa: Path) -> pd.DataFrame:
    """Run amPEPpy on the candidate FASTA via CLI; parse the output TSV.

    amPEPpy CLI:
      ampep predict -m model.pkl -i input.fasta -o output.tsv

    We rely on the default bundled model. If amPEPpy is not installed
    or the model isn't bundled, return NaN scores so the pipeline still
    runs - the consensus list just becomes B2-only.
    """
    tmp_fa.parent.mkdir(parents=True, exist_ok=True)
    with tmp_fa.open("w") as fh:
        for i, s in enumerate(sequences):
            fh.write(f">cand_{i}\n{s}\n")

    out_tsv = tmp_fa.with_suffix(".ampep.tsv")

    # Try amPEPpy. Different versions have different CLI shapes; try the
    # current one first.
    cmds_to_try = [
        ["ampep", "predict", "-m", "amPEPpy/amPEP.model", "-t", "20",
         "-i", str(tmp_fa), "-o", str(out_tsv)],
        ["python3", "-m", "ampep", "predict", "-m", "amPEPpy/amPEP.model",
         "-i", str(tmp_fa), "-o", str(out_tsv)],
    ]

    success = False
    for cmd in cmds_to_try:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if res.returncode == 0 and out_tsv.exists():
                success = True
                print(f"[ampep] scored via: {' '.join(cmd[:2])}", flush=True)
                break
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue

    if not success:
        print("[ampep] WARNING: amPEPpy not callable, returning NaN scores. "
              "Install: pip install ampep", file=sys.stderr)
        return pd.DataFrame({
            "sequence": sequences,
            "ampep_prob": [float("nan")] * len(sequences),
        })

    # Parse: amPEPpy typically outputs: id  prediction  probability
    # Be tolerant of column-name variation.
    try:
        df = pd.read_csv(out_tsv, sep="\t")
    except Exception:
        df = pd.read_csv(out_tsv)

    prob_col = None
    for c in df.columns:
        if c.lower() in ("probability", "prob", "amp_prob", "score"):
            prob_col = c
            break
    if prob_col is None:
        # fall back to last numeric column
        for c in df.columns[::-1]:
            if pd.api.types.is_numeric_dtype(df[c]):
                prob_col = c
                break

    seqs_out = list(df.get("sequence", df.iloc[:, 0]))
    # If amPEPpy output is keyed by id not sequence, we have to re-align by order.
    # Safer: assume order is preserved (it is in amPEPpy CLI).
    return pd.DataFrame({
        "sequence":   sequences,
        "ampep_prob": list(df[prob_col].astype(float))[:len(sequences)],
    })


# ---------------------------------------------------------------------------
# Composite ranking
# ---------------------------------------------------------------------------

def composite_score(row) -> float:
    """Selectivity * stability * external-agreement.

    Each term lives in [0, 1]. NaN external defaults to 0.5 (neutral).
    """
    sel = float(row.b2_amp_prob) * (1.0 - float(row.b2_hemo_prob))
    inst = float(row.instability)
    stab = 1.0 / (1.0 + max(inst, 0.0) / 40.0)
    ext = row.ampep_prob if not pd.isna(row.ampep_prob) else 0.5
    return sel * stab * float(ext)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True,
                    help="FASTA from constrained_generator.py")
    ap.add_argument("--train_fasta", type=Path,
                    default=Path("AMP_positives/processed/all_amp_positives_dedup90.fasta"),
                    help="Training AMP pool for novelty enforcement (CD-HIT-2D)")
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("amplexus/checkpoints/best_model_b2.pt.LOCKED"))
    ap.add_argument("--residue_cache", type=Path,
                    default=Path("amplexus/data/esm2_residue_cache.pt"))
    ap.add_argument("--out_prefix", type=Path,
                    default=Path("results/amr_candidates"))
    ap.add_argument("--cdhit_threads", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top_n", type=int, default=20)
    ap.add_argument("--skip_ampep", action="store_true",
                    help="Skip the amPEPpy external scoring step.")
    args = ap.parse_args()

    # Sanity checks
    for p, label in [(args.candidates, "candidates FASTA"),
                     (args.train_fasta, "training FASTA"),
                     (args.checkpoint, "checkpoint"),
                     (args.residue_cache, "residue cache")]:
        if not p.exists():
            ap.error(f"{label} not found: {p}")

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    work_dir = args.out_prefix.parent / "_score_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # ----- Stage 2: novelty enforcement -----
    novel_fa = work_dir / "candidates_novel.fasta"
    novel_seqs = run_cdhit2d_novelty(args.candidates, args.train_fasta,
                                      novel_fa, threads=args.cdhit_threads)
    total_candidates = sum(1 for _ in SeqIO.parse(str(args.candidates), "fasta"))
    print(f"[novelty] {len(novel_seqs)} of {total_candidates} candidates "
          f"have NO 40%-identity neighbor in training pool", flush=True)

    if not novel_seqs:
        print("[novelty] no novel survivors - nothing to score. "
              "Lower --temperature in the generator or generate more.",
              file=sys.stderr)
        return 1

    novel_list = sorted(novel_seqs)   # deterministic order

    # Step 1: Also persist novel FASTA at a top-level path the shell script
    # can reference (cd-hit-2d writes it inside _score_work/, which is nested).
    novel_top_fa = args.out_prefix.with_name(args.out_prefix.name + "_novel.fasta")
    with novel_top_fa.open("w") as fh:
        for i, s in enumerate(novel_list):
            fh.write(f">novel_{i:05d}\n{s}\n")
    print(f"[novelty] wrote top-level novel FASTA -> {novel_top_fa} "
          f"({len(novel_list)} sequences)", flush=True)

    # Pull biophysical stats from the generator's CSV if available.
    stats_csv = args.candidates.with_suffix(".stats.csv")
    if stats_csv.exists():
        gen_stats = pd.read_csv(stats_csv)
        gen_stats = gen_stats[gen_stats["sequence"].isin(novel_seqs)]
        gen_stats = gen_stats.reset_index(drop=True)
        print(f"[stats] loaded biophysical stats for {len(gen_stats)} novel "
              "candidates from generator output", flush=True)
    else:
        gen_stats = pd.DataFrame({"sequence": novel_list})
        print("[stats] no generator stats CSV found, B2/ampep scores only",
              file=sys.stderr)

    # ----- Preflight: verify residue cache covers all novel sequences -----
    # Fast-fail with an actionable message instead of a mid-batch KeyError after
    # ESM-2/ChemBERTa have already loaded. Key format must match model.py's
    # embed_sequences: seq.upper().strip(). Overlay (if present) is also
    # consulted so we don't false-alarm on already-extended sequences.
    print("[preflight] checking residue cache coverage of novel survivors...",
          flush=True)
    cache = torch.load(str(args.residue_cache), map_location="cpu")
    cache_keys = set(cache.keys()) if isinstance(cache, dict) else set()
    overlay_path = str(args.residue_cache).replace(".pt", "_generated.pt")
    if os.path.isfile(overlay_path):
        overlay = torch.load(overlay_path, map_location="cpu")
        cache_keys |= set(overlay.keys()) if isinstance(overlay, dict) else set()
        del overlay
    del cache

    missing = [s for s in novel_list if s.upper().strip() not in cache_keys]
    if missing:
        miss_fa = args.out_prefix.with_name(
            args.out_prefix.name + "_cache_missing.fasta"
        )
        with miss_fa.open("w") as fh:
            for i, s in enumerate(missing):
                fh.write(f">miss_{i:05d}\n{s}\n")
        print(
            f"\n[preflight] FAIL: {len(missing)}/{len(novel_list)} novel "
            f"sequences are not in the residue cache (or overlay).\n"
            f"  Missing sequences written to: {miss_fa}\n"
            f"  Fix (manual):\n"
            f"    python3 scripts/extend_cache_with_novel.py \\\n"
            f"        --input {miss_fa} \\\n"
            f"        --cache {overlay_path}\n"
            f"  Or re-run the pipeline with --auto_extend_cache.\n",
            file=sys.stderr,
        )
        return 2
    print(f"[preflight] OK: all {len(novel_list)} novel sequences covered.",
          flush=True)
    del cache_keys

    # ----- Stage 3a: B2 (4 experts) -----
    predictor = load_b2_full(args.checkpoint, args.residue_cache,
                                              device=args.device)
    b2_df = score_with_b2(predictor, novel_list)

    # ----- Stage 3b: amPEPpy -----
    if args.skip_ampep:
        ampep_df = pd.DataFrame({"sequence": novel_list,
                                 "ampep_prob": [float("nan")] * len(novel_list)})
        print("[ampep] skipped per --skip_ampep")
    else:
        ampep_df = score_with_ampeppy(novel_list, work_dir / "candidates_for_ampep.fasta")

    # ----- Merge & rank -----
    merged = gen_stats.merge(b2_df, on="sequence").merge(ampep_df, on="sequence")
    merged["composite"] = merged.apply(composite_score, axis=1)

    # Consensus: both validators say AMP-positive.
    # B2 threshold 0.80 (your locked filter), amPEPpy threshold 0.5 (its default).
    merged["b2_amp_pos"]    = merged["b2_amp_prob"] >= 0.80
    merged["ampep_amp_pos"] = (merged["ampep_prob"].fillna(0) >= 0.5)
    merged["consensus_amp"] = merged["b2_amp_pos"] & merged["ampep_amp_pos"]

    merged = merged.sort_values("composite", ascending=False).reset_index(drop=True)

    # Outputs
    all_path = args.out_prefix.with_name(args.out_prefix.name + "_all_scored.csv")
    top_path = args.out_prefix.with_name(args.out_prefix.name + "_top20.csv")
    cons_path = args.out_prefix.with_name(args.out_prefix.name + "_consensus.csv")

    merged.to_csv(all_path, index=False)
    merged.head(args.top_n).to_csv(top_path, index=False)
    merged[merged.consensus_amp].head(args.top_n).to_csv(cons_path, index=False)

    print()
    print(f"[out] all scored:          {all_path}  ({len(merged)} rows)")
    print(f"[out] top {args.top_n} composite:    {top_path}")
    print(f"[out] consensus AMP-pos:   {cons_path}  "
          f"({int(merged.consensus_amp.sum())} candidates)")
    print()
    print("[next] PeptiVerse pass for solubility + half-life on the top list,")
    print("       then hand-curate the synthesis batch from there.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
