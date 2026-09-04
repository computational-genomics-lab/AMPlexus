#!/usr/bin/env python3
"""
build_b3gen_dataset.py  —  GATE 1 for the B3-gen retrain.

Merges Aditya's evidence-tiered sets into the AMPlexus unified corpus and
AUDITS before it writes anything. Nothing is written unless you pass --write.

Run from ~/AMP_peptide_testing_model/ with `conda activate amplexus`:

    python3 build_b3gen_dataset.py --audit
    python3 build_b3gen_dataset.py --audit --write

What it does NOT do: touch best_model_b2.pt, RESULTS_FROZEN.md, or the frozen
ESM-2 cache. Those stay locked.

Design decisions baked in (change them deliberately, not by accident):

 1. Aditya's 335 DBAASP-inactive peptides are added as HARD negatives ON TOP OF
    the existing 8,495 UniProt negatives, not as a replacement. Replacing gives
    a 21:1 ratio, which his own protocol (§5.1) says kills discrimination.
    Keeping both gives ~1:1 overall while still teaching the boundary.
 2. Hard negatives carry sample_weight = HARD_NEG_WEIGHT so the small set
    actually moves the loss.
 3. HemoPI2 is NOT applied to the training corpus at all (his §5.6). It stays a
    generation-time gate. This is the correct version of "put the hemolysis gate
    last" — reordering a conjunctive filter chain is a set-theoretic no-op.
 4. Conflict resolution is tier-dependent (his §5.3): a measured MIC >= 256
    beats an aggregator "AMP" listing. Those positives are dropped, and the
    count is reported.
 5. CD-HIT is NOT optional. Exact dedup only leaves near-identical peptides on
    both sides of the split. The 40% clustering must be re-run because the
    training pool changed; the old matched/novel Gabere strata are invalid for
    this corpus.
"""

import argparse, hashlib, json, re, subprocess, sys
from pathlib import Path
import pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
OUT  = BASE / "unified"
VALID = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

HARD_NEG_WEIGHT = 5.0
LEN_MIN, LEN_MAX = 5, 50

# ---- inputs ---------------------------------------------------------------
ADITYA_DIR   = BASE / "aditya_18826"          # put the 3 CSVs here
P_ADITYA_POS = ADITYA_DIR / "ADITYA_amp_pos_mic32_full.csv"
P_ADITYA_NEG = ADITYA_DIR / "amp_neg_clf.csv"
P_ADITYA_CPPNEG = ADITYA_DIR / "cpp_neg_clf.csv"

P_UNIFIED_OLD = BASE / "unified" / "amplexus_training_unified.csv"

P_GABERE = BASE / "test_sets" / "gabere_noble_2017.fasta"
P_CPP924 = BASE / "test_sets" / "cpp924.csv"

P_OUT_CSV = OUT / "amplexus_training_b3gen.csv"
P_OUT_FA  = OUT / "b3gen_prededup.fasta"
P_REPORT  = BASE / "B3GEN_DATASET_AUDIT.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_seqs(path: Path, col="sequence") -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"MISSING: {path}")
    df = pd.read_csv(path)
    if col not in df.columns:
        sys.exit(f"{path.name}: no '{col}' column. Got {list(df.columns)[:8]}")
    df[col] = df[col].astype(str).str.upper().str.strip()
    return df


def read_fasta(path: Path):
    if not path.exists():
        return []
    seqs, cur = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if cur: seqs.append("".join(cur)); cur = []
        elif line:
            cur.append(line.upper())
    if cur: seqs.append("".join(cur))
    return seqs


def canonical(df, col="sequence"):
    n0 = len(df)
    df = df[df[col].str.match(VALID)]
    df = df[df[col].str.len().between(LEN_MIN, LEN_MAX)]
    df = df.drop_duplicates(subset=col)
    return df, n0 - len(df)


def cdhit2d(query_fa: Path, ref_fa: Path, ident=0.40, word=2):
    """Return set of QUERY sequences with NO hit >= ident in REF."""
    out = query_fa.with_suffix(".novel.fa")
    cmd = ["cd-hit-2d", "-i", str(ref_fa), "-i2", str(query_fa),
           "-o", str(out), "-c", str(ident), "-n", str(word),
           "-M", "16000", "-T", "16", "-d", "0"]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"  [warn] cd-hit-2d unavailable/failed ({e}); skipping identity leak check")
        return None
    return set(read_fasta(out))


def write_fasta(seqs, path: Path):
    with open(path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">s{i}\n{s}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", default=True)
    ap.add_argument("--write", action="store_true",
                    help="actually write the merged corpus")
    ap.add_argument("--skip-identity", action="store_true",
                    help="skip cd-hit-2d leak check (fast, less safe)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"inputs": {}, "stages": {}, "warnings": []}

    # ---------------- load ------------------------------------------------
    pos_a = read_seqs(P_ADITYA_POS)
    neg_a = read_seqs(P_ADITYA_NEG)
    cppneg_a = read_seqs(P_ADITYA_CPPNEG)
    old = read_seqs(P_UNIFIED_OLD)

    for p in (P_ADITYA_POS, P_ADITYA_NEG, P_ADITYA_CPPNEG, P_UNIFIED_OLD):
        rep["inputs"][p.name] = {"n_rows": sum(1 for _ in open(p)) - 1,
                                 "sha256": sha256(p)}

    print(f"Aditya AMP positives (MIC<=32, >=3 sp) : {len(pos_a):,}")
    print(f"Aditya AMP negatives (MIC>=256)        : {len(neg_a):,}")
    print(f"Aditya CPP negatives                   : {len(cppneg_a):,}")
    print(f"Existing unified corpus                : {len(old):,}")

    # sanity: the positive file must actually be the reject_active cohort
    if "verdict" in pos_a.columns:
        vc = pos_a["verdict"].value_counts().to_dict()
        rep["inputs"]["positives_verdicts"] = vc
        assert set(vc) == {"reject_active"}, f"unexpected verdicts: {vc}"
    if "min_MIC_ugml" in pos_a.columns:
        assert pos_a.min_MIC_ugml.max() <= 32.0, "MIC cut violated"
        assert (pos_a.min_MIC_ugml > 0).all(), "zero MIC rows present"
        assert pos_a.n_species.min() >= 3, "species cut violated"
        rep["inputs"]["MIC_median"] = float(pos_a.min_MIC_ugml.median())
        rep["inputs"]["n_species_median"] = float(pos_a.n_species.median())

    pos_a, d1 = canonical(pos_a)
    neg_a, d2 = canonical(neg_a)
    cppneg_a, d3 = canonical(cppneg_a)
    rep["stages"]["dropped_noncanonical_or_len"] = {"pos": d1, "amp_neg": d2, "cpp_neg": d3}

    # ---------------- conflict resolution (his 5.3, tier-1 wins) ----------
    old_pos = set(old.loc[old.amp == 1, "sequence"])
    hardneg = set(neg_a.sequence)
    conflict = old_pos & hardneg
    print(f"\nTier-1 conflicts (old AMP positive, measured MIC>=256): {len(conflict):,}")
    rep["stages"]["tier1_conflicts_positives_removed"] = len(conflict)

    aditya_pos_set = set(pos_a.sequence)
    conflict2 = aditya_pos_set & hardneg
    assert not conflict2, f"internal contradiction in Aditya's own sets: {len(conflict2)}"

    # ---------------- assemble --------------------------------------------
    rows = []

    # existing corpus, minus conflicted positives
    keep_old = old[~((old.amp == 1) & (old.sequence.isin(hardneg)))].copy()
    keep_old["src"] = "amplexus_v1"
    keep_old["sample_weight"] = 1.0
    rows.append(keep_old[["sequence", "amp", "cpp", "hemolytic", "src", "sample_weight"]])

    rows.append(pd.DataFrame({"sequence": sorted(aditya_pos_set),
                              "amp": 1, "cpp": -1, "hemolytic": -1,
                              "src": "dbaasp_mic32", "sample_weight": 1.0}))

    rows.append(pd.DataFrame({"sequence": sorted(hardneg),
                              "amp": 0, "cpp": -1, "hemolytic": -1,
                              "src": "dbaasp_inactive_hardneg",
                              "sample_weight": HARD_NEG_WEIGHT}))

    rows.append(pd.DataFrame({"sequence": sorted(set(cppneg_a.sequence)),
                              "amp": -1, "cpp": 0, "hemolytic": -1,
                              "src": "cpp_neg_tiered",
                              "sample_weight": HARD_NEG_WEIGHT}))

    df = pd.concat(rows, ignore_index=True)

    # cross-source dedup: keep the row with the most known labels, and let a
    # hard negative outrank an aggregator positive.
    prio = {"dbaasp_inactive_hardneg": 3, "cpp_neg_tiered": 3,
            "dbaasp_mic32": 2, "amplexus_v1": 1}
    df["_prio"] = df.src.map(prio).fillna(0)
    df["_known"] = (df[["amp", "cpp", "hemolytic"]] != -1).sum(axis=1)
    df = (df.sort_values(["_prio", "_known"], ascending=False)
            .drop_duplicates(subset="sequence", keep="first")
            .drop(columns=["_prio", "_known"])
            .reset_index(drop=True))

    print("\n--- merged corpus ---")
    print(df.src.value_counts().to_string())
    print(f"\namp=1 {int((df.amp==1).sum()):,}   amp=0 {int((df.amp==0).sum()):,}   "
          f"amp=-1 {int((df.amp==-1).sum()):,}")
    print(f"cpp=1 {int((df.cpp==1).sum()):,}   cpp=0 {int((df.cpp==0).sum()):,}")
    print(f"hemo labelled {int((df.hemolytic!=-1).sum()):,}")
    ratio = (df.amp == 1).sum() / max((df.amp == 0).sum(), 1)
    print(f"AMP pos:neg ratio = {ratio:.2f} : 1   "
          f"({'OK' if ratio < 5 else 'TOO SKEWED — do not train'})")
    rep["stages"]["merged"] = {
        "total": len(df),
        "amp_pos": int((df.amp == 1).sum()),
        "amp_neg": int((df.amp == 0).sum()),
        "amp_hardneg": int((df.src == "dbaasp_inactive_hardneg").sum()),
        "cpp_pos": int((df.cpp == 1).sum()),
        "cpp_neg": int((df.cpp == 0).sum()),
        "amp_pos_neg_ratio": round(float(ratio), 3),
    }
    if ratio >= 5:
        rep["warnings"].append("AMP pos:neg ratio >= 5:1 — discrimination degrades")

    # ---------------- leak check against held-out benchmarks --------------
    gab = set(read_fasta(P_GABERE))
    cpp924 = set(read_seqs(P_CPP924).sequence) if P_CPP924.exists() else set()
    corpus = set(df.sequence)
    exact_g = corpus & gab
    exact_c = corpus & cpp924
    print(f"\nEXACT leak vs Gabere : {len(exact_g)}")
    print(f"EXACT leak vs CPP924 : {len(exact_c)}")
    rep["stages"]["exact_leak"] = {"gabere": len(exact_g), "cpp924": len(exact_c)}
    if exact_g or exact_c:
        rep["warnings"].append("EXACT benchmark leakage present — must be removed")
        df = df[~df.sequence.isin(exact_g | exact_c)].reset_index(drop=True)
        print("  -> removed from corpus")

    if not args.skip_identity and gab:
        write_fasta(sorted(corpus), OUT / "_corpus.fa")
        write_fasta(sorted(gab), OUT / "_gabere.fa")
        novel = cdhit2d(OUT / "_gabere.fa", OUT / "_corpus.fa", 0.40, 2)
        if novel is not None:
            n_matched = len(gab) - len(novel)
            print(f"Gabere strata under THIS corpus: matched {n_matched:,} / "
                  f"novel {len(novel):,}  (old strata are invalid)")
            rep["stages"]["gabere_strata_recomputed"] = {
                "matched": n_matched, "novel": len(novel)}
            write_fasta(sorted(novel), BASE / "test_sets" / "gabere_novel_b3gen.fa")

    # ---------------- write ------------------------------------------------
    P_REPORT.write_text(json.dumps(rep, indent=2))
    print(f"\naudit -> {P_REPORT}")

    if args.write:
        df.to_csv(P_OUT_CSV, index=False)
        write_fasta(df.sequence.tolist(), P_OUT_FA)
        print(f"corpus -> {P_OUT_CSV}  ({len(df):,} rows)")
        print(f"fasta  -> {P_OUT_FA}")
        print("\nNEXT (gate 2), do not skip:")
        print(f"  cd-hit -i {P_OUT_FA} -o {OUT/'b3gen_dedup90.fasta'} "
              f"-c 0.90 -n 5 -M 16000 -T 16 -d 0")
        print(f"  cd-hit -i {OUT/'b3gen_dedup90.fasta'} -o {OUT/'b3gen_clusters40.fasta'} "
              f"-c 0.40 -n 2 -M 16000 -T 16 -d 0")
        print("  then re-run split_40pct_identity.py on the NEW clusters")
    else:
        print("\n(dry run — nothing written. add --write when the counts look right)")


if __name__ == "__main__":
    main()
