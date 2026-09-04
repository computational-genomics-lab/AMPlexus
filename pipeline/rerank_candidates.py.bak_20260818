#!/usr/bin/env python3
"""
rerank_candidates.py — post-hoc reranker for scored AMP candidates

REVISION 2026-08-18
-------------------
The previous version ranked by  (1-hemo) * CPP * (1-unc)  and did NOT use
b2_amp_prob at all. That was a rational response to a broken input: under the
three-expert scorer (LanguageExpert routed out of PlexusGate), b2_amp_prob was
inert — median 0.99, range 0.91-1.00 — because the scorer had been reduced to
reading back the generator's own biophysical constraints. Ranking therefore
degenerated onto the CPP head (rerank_score vs b2_cpp_prob, r = 0.98).

Under the corrected 4-expert B2:
  - b2_amp_prob spans 0.007-0.992 (mean 0.755) -> USE, primary signal
  - ampep_prob   spans 0.083-0.935 (mean 0.618) -> USE, independent validator
  - b2_amp_unc   mean 0.421                      -> USE as a hard gate
  - b2_hemo_prob AUROC 0.61-0.71 on external 833 -> REPORT ONLY, do not gate
  - b2_cpp_prob  orthogonal to antimicrobial activity -> REPORT ONLY

Independence of the two ranking signals is established, not assumed. OLS of each
classifier on sequence composition over 626 candidates:
    b2_amp_prob ~ f_W  beta=+1.64  p<1e-11   |  charge p=0.99  (null)
    ampep_prob  ~ f_W  p=0.16 (null)         |  charge p<1e-13
The two read different chemistry (Trp-mediated interface insertion vs. net
cationicity), so requiring both to agree is a genuine two-mechanism criterion
rather than one criterion measured twice.

Strategy:
  1. FATAL if ampep_prob is entirely null (the --skip_ampep failure mode:
     NaN > threshold evaluates False, silently turning "not measured" into
     "predicted negative" for every row).
  2. Hard filter: amp_prob >= amp_min, ampep_prob >= ampep_min, unc <= unc_max.
  3. Rank by the mean of the two independent classifier probabilities.
  4. Cluster survivors at --sim_thresh identity so near-duplicates don't
     occupy multiple slots.
  5. One representative per cluster, up to --top_n.

Usage:
  python3 rerank_candidates.py \\
      --scored results/.../scored_all_scored.csv \\
      --out    results/.../reranked_top10.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance. O(len(a)*len(b)) — fine for peptides up to ~30 AA."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            curr[j] = min(ins, dele, sub)
        prev = curr
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """1 - normalized edit distance, normalized to the longer sequence."""
    if not a and not b:
        return 1.0
    return 1.0 - edit_distance(a, b) / max(len(a), len(b))


def greedy_cluster(seqs: list, threshold: float = 0.60) -> list:
    """Greedy clustering. Each sequence joins the earliest cluster whose
    representative it matches at >= threshold identity, else starts its own."""
    reps, cluster_ids = [], []
    for s in seqs:
        assigned = None
        for cid, rep in enumerate(reps):
            if similarity(s, rep) >= threshold:
                assigned = cid
                break
        if assigned is None:
            assigned = len(reps)
            reps.append(s)
        cluster_ids.append(assigned)
    return cluster_ids


def check_required_columns(df: pd.DataFrame) -> None:
    """Fail loudly on missing or all-null ranking inputs.

    The all-null check exists because `--skip_ampep` left ampep_prob present as
    a header but empty as data across every batch in results/batches/. Pandas
    then evaluated NaN >= threshold as False, so ampep_amp_pos and consensus_amp
    were False for every row — false negatives presented as measurements.
    """
    required = ["sequence", "b2_amp_prob", "ampep_prob", "b2_amp_unc"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(
            f"FATAL: scored CSV is missing required column(s): {missing}\n"
            f"       present: {list(df.columns)}"
        )

    if df["ampep_prob"].isna().all():
        raise SystemExit(
            "FATAL: ampep_prob is present but entirely null.\n"
            "       Consensus ranking would be a false negative for every row.\n"
            "       Cause: score_candidates.py ran with --skip_ampep, or the\n"
            "       amPEPpy subprocess failed and returned NaN scores.\n"
            "       Check the scoring log for: '[ampep] WARNING: amPEPpy not callable'\n"
            "       amPEPpy needs an explicit model path:\n"
            "         ampep predict -m amPEPpy/amPEP.model -i in.fasta -o out.tsv"
        )

    if df["b2_amp_prob"].isna().all():
        raise SystemExit("FATAL: b2_amp_prob is entirely null — B2 scoring did not run.")

    n_null = int(df["ampep_prob"].isna().sum())
    if n_null:
        print(f"[warn] {n_null}/{len(df)} rows have null ampep_prob; "
              f"these are excluded from ranking.", file=sys.stderr)

    # Inertness check: if amp_prob has collapsed to a narrow band, the scorer is
    # probably circular with the generator (the three-expert failure signature).
    spread = df["b2_amp_prob"].max() - df["b2_amp_prob"].min()
    if spread < 0.15:
        print(f"[warn] b2_amp_prob spans only {spread:.3f} "
              f"({df['b2_amp_prob'].min():.3f}-{df['b2_amp_prob'].max():.3f}). "
              f"This is the signature of a scorer that is circular with the "
              f"generator. Verify all four experts are active.", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", type=Path,
                    default=Path("results/amr_candidates_all_scored.csv"))
    ap.add_argument("--out", type=Path,
                    default=Path("results/amr_candidates_reranked_top10.csv"))
    ap.add_argument("--out_pool", type=Path,
                    default=Path("results/amr_candidates_reranked_strict_pool.csv"),
                    help="Full consensus pool, ranked, before clustering.")

    # --- ranking gates (defaults calibrated against 4-expert B2) ---
    ap.add_argument("--amp_min", type=float, default=0.80,
                    help="Minimum 4-expert B2 amp_prob.")
    ap.add_argument("--ampep_min", type=float, default=0.65,
                    help="Minimum amPEPpy probability (independent validator).")
    ap.add_argument("--unc_max", type=float, default=0.35,
                    help="Maximum MC-dropout uncertainty. Pool mean is ~0.42; "
                         "the legacy 0.08 was tuned against the three-expert "
                         "scorer and admits almost nothing under 4-expert B2.")

    # --- reported covariates, gating disabled by default ---
    ap.add_argument("--hemo_max", type=float, default=None,
                    help="Optional b2_hemo_prob ceiling. OFF by default: the "
                         "hemolytic head scores AUROC 0.61-0.71 on the external "
                         "833-peptide set (vs 0.9643 internally) and misclassifies "
                         "melittin. Use HemoPI-2 / HLPpred-Fuse instead.")
    ap.add_argument("--cpp_min", type=float, default=None,
                    help="Optional b2_cpp_prob floor. OFF by default: cell "
                         "penetration is orthogonal to antimicrobial activity, "
                         "and gating on it is what drove the r=0.98 CPP "
                         "correlation in the previous reranker.")

    ap.add_argument("--max_cys", type=int, default=None,
                    help="Optional cysteine ceiling. --max_cys 0 selects the "
                         "Cys-free T1 tier (no capping or disulfide ambiguity).")
    ap.add_argument("--sim_thresh", type=float, default=0.60,
                    help="Sequences at >= this identity share a cluster.")
    ap.add_argument("--top_n", type=int, default=10)
    args = ap.parse_args()

    if not args.scored.exists():
        ap.error(f"scored CSV not found: {args.scored}")

    df = pd.read_csv(args.scored)
    n_total = len(df)
    check_required_columns(df)

    # ----- Hard filter -----
    sel = df[(df.b2_amp_prob >= args.amp_min)
           & (df.ampep_prob  >= args.ampep_min)
           & (df.b2_amp_unc  <= args.unc_max)].copy()
    print(f"[filter] {len(sel)} / {n_total} pass consensus band "
          f"(amp>={args.amp_min}, ampep>={args.ampep_min}, unc<={args.unc_max})")

    if args.hemo_max is not None:
        before = len(sel)
        sel = sel[sel.b2_hemo_prob <= args.hemo_max]
        print(f"[filter] hemo<={args.hemo_max}: {len(sel)} / {before} "
              f"(NOTE: hemo head fails external validation; prefer HemoPI-2)")

    if args.cpp_min is not None:
        before = len(sel)
        sel = sel[sel.b2_cpp_prob >= args.cpp_min]
        print(f"[filter] cpp>={args.cpp_min}: {len(sel)} / {before}")

    sel["n_cys"] = sel["sequence"].str.count("C")
    if args.max_cys is not None:
        before = len(sel)
        sel = sel[sel.n_cys <= args.max_cys]
        print(f"[filter] n_cys<={args.max_cys}: {len(sel)} / {before}")

    sel["tier"] = sel["n_cys"].apply(
        lambda n: "T1_linear" if n == 0 else ("T3_singleCys" if n == 1 else "T2_multiCys"))

    # ----- Consensus rank: mean of two mechanistically independent classifiers -----
    sel["rerank_score"] = (sel["b2_amp_prob"] + sel["ampep_prob"]) / 2.0
    sel = sel.sort_values("rerank_score", ascending=False).reset_index(drop=True)
    sel.to_csv(args.out_pool, index=False)
    print(f"[out]    consensus pool (ranked): {args.out_pool}  ({len(sel)} rows)")

    if len(sel) < args.top_n:
        print(f"[warn] pool ({len(sel)}) smaller than top_n ({args.top_n}).",
              file=sys.stderr)

    if len(sel) == 0:
        empty = sel.copy()
        empty["cluster_id"] = pd.Series(dtype=int)
        empty.to_csv(args.out, index=False)
        print(f"[out]    top 0: {args.out}  (empty; no candidates in band)")
        print("\n=== SHORTLIST ===\n(empty)")
        print(f"\n[note] loosen --amp_min ({args.amp_min}), --ampep_min "
              f"({args.ampep_min}), or --unc_max ({args.unc_max}).", file=sys.stderr)
        return 0

    # ----- Diversity clustering -----
    cluster_ids = greedy_cluster(sel["sequence"].tolist(), threshold=args.sim_thresh)
    sel["cluster_id"] = cluster_ids
    print(f"[clust]  {max(cluster_ids) + 1} clusters at {args.sim_thresh:.0%} identity")

    picked, seen = [], set()
    for _, row in sel.iterrows():
        if row["cluster_id"] in seen:
            continue
        seen.add(row["cluster_id"])
        picked.append(row)
        if len(picked) >= args.top_n:
            break

    top = pd.DataFrame(picked).reset_index(drop=True)
    top.insert(0, "synth_order", range(1, len(top) + 1))
    top.to_csv(args.out, index=False)

    # ----- Display -----
    print(f"\n[out]    top {len(top)} (diverse): {args.out}\n")
    print("=== SHORTLIST ===")
    desired = ["synth_order", "id", "sequence", "length", "charge", "instability",
               "b2_amp_prob", "ampep_prob", "rerank_score", "b2_amp_unc",
               "b2_hemo_prob", "b2_cpp_prob", "n_cys", "tier", "cluster_id"]
    available = [c for c in desired if c in top.columns]
    missing = [c for c in desired if c not in top.columns]
    if missing:
        print(f"[note] display columns absent from scored CSV: {missing}", file=sys.stderr)
    print(top[available].to_string(index=False))

    # Trp diagnostic — the feature 4-expert B2 actually selects on.
    fw = top["sequence"].str.count("W") / top["sequence"].str.len()
    print(f"\n[trp]    shortlist f_W: mean {fw.mean():.4f}  range "
          f"{fw.min():.4f}-{fw.max():.4f}")
    print("         4-expert B2 amp_prob is Trp-driven (OLS beta=1.64, p<1e-11);")
    print("         net charge is null (p=0.99). High f_W predicts higher")
    print("         hemolysis (HemoPI-2 HC50 63.9 vs 96.2 uM, p=0.011).")

    if len(top) < args.top_n:
        print(f"\n[note] only {len(top)} distinct clusters in the pool. "
              f"Loosen --sim_thresh or the gates if more are needed.", file=sys.stderr)

    print("\n[next] b2_hemo_prob above is REPORTED, not gated. Run the shortlist")
    print("       through HemoPI-2 and HLPpred-Fuse before committing to synthesis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
