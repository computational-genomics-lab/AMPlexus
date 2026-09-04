#!/usr/bin/env python3
"""
diagnose_truncation.py — quantify the ESM-2 cache truncation found by
scripts/gate2_forward_check.py.

FINDING: embed_sequences returns 62 residue positions for a 92-residue peptide.
The cached per-residue embeddings are truncated, almost certainly at tokenizer
max_length=64 (minus BOS/EOS) during cache construction. The mask correctly
reports the truncated length, so nothing downstream errors -- the tail of every
long sequence is simply absent from the model's input.

THE QUESTION THAT MATTERS. If novel-stratum sequences are systematically longer
than matched-stratum sequences, then part of the matched/novel AUROC gap
(0.8535 vs 0.7432) could be truncation rather than homology. That would be an
alternative explanation for the paper's headline finding and has to be ruled in
or out before publication.

Read-only. Run from ~/AMP_peptide_testing_model/.

    python3 diagnose_truncation.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

BASE = Path("~/AMP_peptide_testing_model").expanduser()
FROZEN = BASE / "amplexus" / "data" / "esm2_residue_cache.pt"


def read_fa(p):
    out, hdr, cur = [], None, []
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            if hdr is not None and cur:
                out.append((hdr, "".join(cur)))
            hdr, cur = line[1:], []
        elif line:
            cur.append(line.upper())
    if hdr is not None and cur:
        out.append((hdr, "".join(cur)))
    return out


# ---- 1. establish the cap empirically ------------------------------------
print("=== 1. cache truncation limit ===")
cache = torch.load(FROZEN, map_location="cpu")
rows = []
for seq, emb in cache.items():
    rows.append((len(seq), emb.shape[0]))
    if len(rows) >= 40000:
        break
df = pd.DataFrame(rows, columns=["seq_len", "emb_len"])
df["truncated"] = df.emb_len < df.seq_len
cap = int(df.loc[df.truncated, "emb_len"].max()) if df.truncated.any() else None
print(f"  cache entries examined : {len(df):,}")
print(f"  truncated entries      : {int(df.truncated.sum()):,} "
      f"({100*df.truncated.mean():.2f}%)")
print(f"  observed cap           : {cap}")
if cap:
    long = df[df.seq_len > cap]
    print(f"  entries longer than cap: {len(long):,}")
    print(f"  mean residues LOST per truncated entry: "
          f"{(long.seq_len - long.emb_len).mean():.1f}")
    print(f"  max residues lost      : {int((long.seq_len - long.emb_len).max())}")
assert cap, "no truncation detected in the cache -- re-check gate2 output"

# ---- 2. training corpus exposure -----------------------------------------
print("\n=== 2. training corpus exposure ===")
tr = pd.read_csv(BASE / "unified" / "amplexus_training_unified.csv")
tr["L"] = tr.sequence.astype(str).str.len()
for lab, name in ((1, "amp positives"), (0, "amp negatives")):
    s = tr[tr.amp == lab]
    n = int((s.L > cap).sum())
    print(f"  {name:<16} n={len(s):>6,}  truncated {n:>5,} ({100*n/max(len(s),1):5.2f}%)"
          f"   mean len {s.L.mean():.1f}")

# ---- 3. THE CONFOUND TEST ------------------------------------------------
print(f"\n=== 3. Gabere strata: is truncation confounded with matched/novel? ===")
rep = {"cap": cap}
for stratum in ("matched", "novel"):
    p = BASE / "test_sets" / f"gabere_clean_{stratum}_train_only.fasta"
    if not p.exists():
        print(f"  [skip] {p.name} missing")
        continue
    recs = read_fa(p)
    L = np.array([len(s) for _, s in recs])
    pos = np.array(["AMP=1" in h.upper() for h, _ in recs])
    tr_frac = (L > cap).mean()
    rep[stratum] = {
        "n": len(recs), "mean_len": float(L.mean()),
        "frac_truncated": float(tr_frac),
        "frac_trunc_pos": float((L[pos] > cap).mean()) if pos.any() else None,
        "frac_trunc_neg": float((L[~pos] > cap).mean()) if (~pos).any() else None,
        "mean_len_pos": float(L[pos].mean()) if pos.any() else None,
        "mean_len_neg": float(L[~pos].mean()) if (~pos).any() else None,
    }
    r = rep[stratum]
    print(f"  {stratum:<8} n={r['n']:>6,}  mean len {r['mean_len']:6.1f}  "
          f"truncated {100*r['frac_truncated']:5.2f}%")
    print(f"           positives: mean len {r['mean_len_pos']:6.1f}, "
          f"truncated {100*r['frac_trunc_pos']:5.2f}%")
    print(f"           negatives: mean len {r['mean_len_neg']:6.1f}, "
          f"truncated {100*r['frac_trunc_neg']:5.2f}%")

if "matched" in rep and "novel" in rep:
    d = rep["novel"]["frac_truncated"] - rep["matched"]["frac_truncated"]
    print(f"\n  novel - matched truncation rate: {100*d:+.2f} pp")
    if abs(d) < 0.02:
        print("  -> NOT confounded. Truncation exposure is comparable across strata;")
        print("     it cannot explain the matched/novel AUROC gap.")
    else:
        print("  -> POSSIBLE CONFOUND. Truncation differs between strata. The")
        print("     matched/novel gap must be re-tested on the length-restricted")
        print("     subset (sequences <= cap) before the headline claim stands.")

    # within-class asymmetry matters more than the overall rate
    for stratum in ("matched", "novel"):
        r = rep[stratum]
        asym = r["frac_trunc_pos"] - r["frac_trunc_neg"]
        flag = "  <-- class-asymmetric" if abs(asym) > 0.05 else ""
        print(f"  {stratum} pos-neg truncation asymmetry: {100*asym:+.2f} pp{flag}")

# ---- 4. the decisive re-test ---------------------------------------------
print(f"""
=== 4. decisive test ===
Build length-restricted strata (all sequences <= {cap} aa, i.e. untruncated) and
re-run the benchmark. If the matched/novel gap survives, truncation is not the
explanation and the headline stands with a documented limitation.

  python3 - <<'EOF'
  from pathlib import Path
  B = Path.home()/"AMP_peptide_testing_model"/"test_sets"
  CAP = {cap}
  for st in ("matched","novel"):
      src = B/f"gabere_clean_{{st}}_train_only.fasta"
      dst = B/f"gabere_clean_{{st}}_le{cap}.fasta"
      out, hdr, cur, n = [], None, [], 0
      for line in open(src):
          line=line.strip()
          if line.startswith(">"):
              if hdr and cur and len("".join(cur))<=CAP: out.append((hdr,"".join(cur)))
              hdr,cur=line[1:],[]
          elif line: cur.append(line.upper())
      if hdr and cur and len("".join(cur))<=CAP: out.append((hdr,"".join(cur)))
      with open(dst,"w") as f:
          for h,s in out: f.write(f">{{h}}\\n{{s}}\\n")
      npos=sum(1 for h,_ in out if "AMP=1" in h.upper())
      print(f"{{st}}: {{len(out)}} seqs ({{npos}} pos) -> {{dst.name}}")
  EOF

  for s in matched novel; do
    python3 benchmark.py --checkpoint amplexus/checkpoints/best_model_b2.pt \\
      --gabere test_sets/gabere_clean_${{s}}_le{cap}.fasta 2>&1 | grep "Gabere-Noble"
  done

Compare against the full-length figures: matched 0.8535, novel 0.7432.
""")

(BASE / "TRUNCATION_AUDIT.json").write_text(json.dumps(rep, indent=2))
print(f"wrote {BASE/'TRUNCATION_AUDIT.json'}")
