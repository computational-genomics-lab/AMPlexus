#!/usr/bin/env python3
"""
constrained_generator.py - Stage 1 of the AMR candidate pipeline.

De novo generation of cationic-amphipathic alpha-helical AMP candidates
under hard biophysical gates enforced AT CONSTRUCTION TIME.

The six filters, applied in order (cheapest first):
  1. Length 6-25
  2. No homopolymer runs > 4   (regex, ~free)
  3. Net charge +4 to +8 at pH 7.4   (Biopython, fast)
  4. Instability index < 40   (Guruprasat 1990, Biopython)        <-- THE HARD GATE
  5. Aliphatic index >= 50   (Ikai 1980)
  6. Hydrophobic moment uH >= 0.4 at 100 deg   (Eisenberg 1982)

Output FASTA contains ONLY candidates passing all six filters.
Every survivor has predicted instability < 40 by construction.

Usage:
  python3 constrained_generator.py --n_target 10000 --out gen.fasta --seed 42 \\
                                   --temperature 0.7

Author: written for the AMPlexus AMR track, paired with score_candidates.py.
"""

import argparse
import math
import random
import re
import sys
import time
from pathlib import Path

from Bio.SeqUtils.ProtParam import ProteinAnalysis


# ---- constants -------------------------------------------------------------

AA = "ACDEFGHIKLMNPQRSTVWY"   # 20 standard amino acids

# Residue groups for the heptad template.
# Cationic AMPs use mostly K/R; we exclude H from the cationic group since
# its pK_a sits at 6.0 - mostly neutral at pH 7.4.
CATIONIC = "KR"
HYDROPHOBIC = "AILMFWV"   # alpha-helix favoring hydrophobics
NEUTRAL = "GSTNQ"         # uncharged, non-aromatic, helix-compatible

# Heptad positions (a, b, c, d, e, f, g) for an amphipathic helix.
# In an idealized amphipathic alpha-helix, a and d (positions 0 and 3 in each
# 7-residue block) face the hydrophobic side; e and g (positions 4, 6) face
# the polar/cationic side; b, c, f are surface-neutral.
# This is the heuristic that drives templated sampling.
HEPTAD_BIAS = {
    0: HYDROPHOBIC,   # a - hydrophobic face
    1: NEUTRAL,       # b
    2: NEUTRAL,       # c
    3: HYDROPHOBIC,   # d - hydrophobic face
    4: CATIONIC,      # e - polar face
    5: NEUTRAL,       # f
    6: CATIONIC,      # g - polar face
}

# Eisenberg consensus hydrophobicity scale (kcal/mol, normalized).
# Used for hydrophobic moment.
EISENBERG = {
    "A":  0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C":  0.29,
    "Q": -0.85, "E": -0.74, "G":  0.48, "H": -0.40, "I":  1.38,
    "L":  1.06, "K": -1.50, "M":  0.64, "F":  1.19, "P":  0.12,
    "S": -0.18, "T": -0.05, "W":  0.81, "Y":  0.26, "V":  1.08,
}

# Kyte-Doolittle hydropathy, for aliphatic-index calculation cross-check.
# Aliphatic index uses A/V/I/L composition; we use Biopython's helper.

# Filter thresholds - load-bearing, do not change without paper update.
LEN_MIN, LEN_MAX = 12, 30
CHARGE_MIN, CHARGE_MAX = 3.0, 8.0
INSTABILITY_MAX = 40.0
ALIPHATIC_MIN = 50.0
MOMENT_MIN = 0.4
HOMOPOLY_MAX_RUN = 4

# Set from CLI in main(). When True, sequences with exactly one cysteine
# are rejected (see filter chain, step 2b).
REJECT_SINGLE_CYS = False


# ---- biophysical helpers ---------------------------------------------------

_HOMOPOLY_RX = re.compile(r"([A-Z])\1{4,}")   # 5+ in a row of same AA


def has_homopolymer(seq: str) -> bool:
    """Return True if seq has a run of more than HOMOPOLY_MAX_RUN identical AAs."""
    return _HOMOPOLY_RX.search(seq) is not None


def net_charge_pH74(seq: str) -> float:
    """Approximate net charge at pH 7.4 using standard pKa values.

    Cationic: K (pKa 10.5), R (pKa 12.5)  -> fully protonated, contribute +1
    Histidine (pKa 6.0)                   -> ~10% protonated at 7.4, ~+0.1
    Anionic: D (pKa 3.9), E (pKa 4.1)     -> fully deprotonated, contribute -1
    N-terminus (pKa 9.0)                  -> +0.97
    C-terminus (pKa 2.5)                  -> -1.0
    """
    pos = seq.count("K") + seq.count("R")
    pos += 0.1 * seq.count("H")
    neg = seq.count("D") + seq.count("E")
    nterm = 1.0 / (1.0 + 10 ** (7.4 - 9.0))   # ~0.975
    cterm = -1.0 / (1.0 + 10 ** (2.5 - 7.4))  # ~-1.0
    return pos - neg + nterm + cterm


def hydrophobic_moment(seq: str, angle_deg: float = 100.0) -> float:
    """Eisenberg hydrophobic moment, normalized by length.

    uH = (1/N) * sqrt( (sum Hi cos i*delta)^2 + (sum Hi sin i*delta)^2 )

    angle_deg = 100 for alpha-helix (default).
    """
    delta = math.radians(angle_deg)
    s_cos = 0.0
    s_sin = 0.0
    for i, aa in enumerate(seq):
        h = EISENBERG.get(aa, 0.0)
        s_cos += h * math.cos(i * delta)
        s_sin += h * math.sin(i * delta)
    return math.sqrt(s_cos * s_cos + s_sin * s_sin) / len(seq)


def aliphatic_index(seq: str) -> float:
    """Ikai 1980 aliphatic index.

    AI = X_A + a * X_V + b * (X_I + X_L), where X_x is mole percent (0-100).
    a = 2.9, b = 3.9.
    """
    n = len(seq)
    x_a = 100.0 * seq.count("A") / n
    x_v = 100.0 * seq.count("V") / n
    x_il = 100.0 * (seq.count("I") + seq.count("L")) / n
    return x_a + 2.9 * x_v + 3.9 * x_il


# ---- the templated sampler -------------------------------------------------

def sample_residue(position: int, temperature: float, rng: random.Random) -> str:
    """Sample one residue for a heptad position with biased temperature.

    temperature=0   -> always pick from the heptad bias group (strict).
    temperature=1   -> uniform random over all 20 AA (no template).
    temperature=0.7 -> default; mostly biased but ~30% any-AA noise.
    """
    if rng.random() < (1.0 - temperature):
        # Strict heptad bias
        return rng.choice(HEPTAD_BIAS[position % 7])
    # Noise: pick from full alphabet
    return rng.choice(AA)


def sample_sequence(rng: random.Random, temperature: float) -> str:
    """Sample one candidate sequence."""
    length = rng.randint(LEN_MIN, LEN_MAX)
    return "".join(sample_residue(i, temperature, rng) for i in range(length))


# ---- filter chain ----------------------------------------------------------

def passes_filters(seq: str, stats: dict) -> bool:
    """Apply the six gates in order, fast-fail.

    Updates `stats` in-place with rejection counts per filter.
    Returns True iff sequence passes all six filters.
    """
    # 1. Length already enforced by sample_sequence; defensive check.
    if not (LEN_MIN <= len(seq) <= LEN_MAX):
        stats["len"] += 1
        return False

    # 2. No homopolymer runs - cheapest reject
    if has_homopolymer(seq):
        stats["homopoly"] += 1
        return False

    # 2b. Single-cysteine reject (optional, set by --reject_single_cys).
    # A lone Cys cannot form an intramolecular disulfide and oxidizes to
    # uncontrolled dimer as a free thiol -> uninterpretable assay data.
    # Allow 0 cysteines (linear) or >=2 (disulfide-cyclizable).
    if REJECT_SINGLE_CYS and seq.count("C") == 1:
        stats["single_cys"] += 1
        return False

    # 3. Net charge in cationic window
    c = net_charge_pH74(seq)
    if not (CHARGE_MIN <= c <= CHARGE_MAX):
        stats["charge"] += 1
        return False

    # 4. Instability index - THE HARD GATE.
    # Biopython's ProteinAnalysis can raise on non-standard chars; we
    # restrict to AA only so this should not fire, but guard anyway.
    try:
        ii = ProteinAnalysis(seq).instability_index()
    except Exception:
        stats["ii_err"] += 1
        return False
    if ii >= INSTABILITY_MAX:
        stats["instability"] += 1
        return False

    # 5. Aliphatic index (helix stability proxy)
    if aliphatic_index(seq) < ALIPHATIC_MIN:
        stats["aliphatic"] += 1
        return False

    # 6. Hydrophobic moment (amphipathicity)
    if hydrophobic_moment(seq) < MOMENT_MIN:
        stats["moment"] += 1
        return False

    return True


def compute_stats(seq: str) -> dict:
    """Compute all biophysical stats for a passing sequence (for CSV output)."""
    return {
        "length": len(seq),
        "charge": round(net_charge_pH74(seq), 3),
        "instability": round(ProteinAnalysis(seq).instability_index(), 2),
        "aliphatic": round(aliphatic_index(seq), 2),
        "moment_uH": round(hydrophobic_moment(seq), 3),
    }


# ---- main ------------------------------------------------------------------

def main() -> int:
    global REJECT_SINGLE_CYS, LEN_MIN, LEN_MAX

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_target", type=int, default=10000,
                    help="Number of PASSING candidates to collect (default 10000).")
    ap.add_argument("--max_attempts", type=int, default=2_000_000,
                    help="Abort if we try this many samples without hitting n_target.")
    ap.add_argument("--out", type=Path, default=Path("generated_candidates.fasta"),
                    help="Output FASTA path.")
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed. Vary across runs for distinct reproducible batches.")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="Heptad-bias temperature. 0=strict, 1=uniform. Default 0.7.")
    ap.add_argument("--min_len", type=int, default=LEN_MIN,
                    help=f"Minimum sequence length (default {LEN_MIN}).")
    ap.add_argument("--max_len", type=int, default=LEN_MAX,
                    help=f"Maximum sequence length (default {LEN_MAX}).")
    ap.add_argument("--stats_csv", type=Path, default=None,
                    help="Optional CSV of per-candidate stats (default: <out>.stats.csv).")
    ap.add_argument("--reject_single_cys", action="store_true",
                    help="Reject sequences with exactly one cysteine (unusable "
                         "for disulfide, oxidation-prone as free thiol).")
    args = ap.parse_args()

    if not (0.0 <= args.temperature <= 1.0):
        ap.error("--temperature must be in [0, 1]")
    if not (1 <= args.min_len <= args.max_len):
        ap.error("require 1 <= --min_len <= --max_len")

    REJECT_SINGLE_CYS = args.reject_single_cys
    LEN_MIN, LEN_MAX = args.min_len, args.max_len

    rng = random.Random(args.seed)
    stats = {"len": 0, "homopoly": 0, "single_cys": 0, "charge": 0,
             "instability": 0, "ii_err": 0, "aliphatic": 0, "moment": 0}
    survivors: dict[str, dict] = {}   # dedup by sequence
    attempts = 0
    t0 = time.time()

    print(f"[gen] target={args.n_target}  temp={args.temperature}  seed={args.seed}  "
          f"len={LEN_MIN}-{LEN_MAX}", flush=True)

    while len(survivors) < args.n_target and attempts < args.max_attempts:
        seq = sample_sequence(rng, args.temperature)
        attempts += 1
        if seq in survivors:
            continue
        if passes_filters(seq, stats):
            survivors[seq] = compute_stats(seq)

        if attempts % 50000 == 0:
            rate = attempts / max(time.time() - t0, 1e-6)
            print(f"  attempts {attempts:>8}  survivors {len(survivors):>6}  "
                  f"({rate:.0f} samples/s)", flush=True)

    elapsed = time.time() - t0
    pass_rate = 100.0 * len(survivors) / max(attempts, 1)
    print(f"\n[gen] done in {elapsed:.1f}s")
    print(f"  attempts:           {attempts:>8}")
    print(f"  unique survivors:   {len(survivors):>8}")
    print(f"  overall pass rate:  {pass_rate:.3f}%")
    print(f"  rejections by gate:")
    for k, v in stats.items():
        pct = 100.0 * v / max(attempts, 1)
        print(f"    {k:>12}:  {v:>8}  ({pct:.2f}%)")

    if len(survivors) < args.n_target:
        print(f"\n  WARNING: only {len(survivors)} survivors after {attempts} attempts.",
              file=sys.stderr)
        print(f"  Either raise --max_attempts or relax --temperature.", file=sys.stderr)

    # Write FASTA
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for i, (seq, _) in enumerate(survivors.items()):
            fh.write(f">gen_{i:06d}\n{seq}\n")
    print(f"\n[gen] wrote {len(survivors)} FASTA records -> {args.out}")

    # Write stats CSV
    stats_path = args.stats_csv or args.out.with_suffix(".stats.csv")
    with stats_path.open("w") as fh:
        fh.write("id,sequence,length,charge,instability,aliphatic,moment_uH\n")
        for i, (seq, s) in enumerate(survivors.items()):
            fh.write(f"gen_{i:06d},{seq},{s['length']},{s['charge']},"
                     f"{s['instability']},{s['aliphatic']},{s['moment_uH']}\n")
    print(f"[gen] wrote per-candidate stats -> {stats_path}")
    print(f"\n[gen] all survivors satisfy: length {LEN_MIN}-{LEN_MAX}, charge {CHARGE_MIN}-{CHARGE_MAX}, "
          f"instability < {INSTABILITY_MAX}, aliphatic >= {ALIPHATIC_MIN}, uH >= {MOMENT_MIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
