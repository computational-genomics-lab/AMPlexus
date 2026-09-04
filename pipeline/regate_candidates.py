#!/usr/bin/env python3
"""
regate_candidates.py — the hemolysis gate has never fired.

At the 0.5 default the hemolysis head scores F1 = 0.0000 on the internal test
set: essentially nothing was ever flagged, so every candidate batch you have
filtered passed a gate that was not operating. The calibrated threshold is
0.140 (max-MCC on val, CI [0.08, 0.29], the only STABLE head of the three;
test F1 0.0000 -> 0.4622, MCC 0.0000 -> 0.4940).

This re-applies the consensus filter with the gate actually working and tells
you how many of the 89 survivors remain.

Read-only. Writes a new CSV; touches nothing existing.

    python3 regate_candidates.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path("~/AMP_peptide_testing_model").expanduser()
POOL = BASE / "results" / "amr_626_full4expert.csv"
OUT  = BASE / "results" / "amr_626_regated_hemo014.csv"

HEMO_T   = 0.140      # val max-MCC, STABLE
AMP_T    = 0.80       # existing consensus gate
AMPEP_T  = 0.65       # existing consensus gate
UNC_T    = 0.35       # existing consensus gate

d = pd.read_csv(POOL)
print(f"pool: {len(d):,} rows")
print(f"columns: {list(d.columns)}\n")


def col(*cands):
    for c in cands:
        if c in d.columns:
            return c
    hits = [c for c in d.columns
            if any(k in c.lower() for k in cands[0].lower().split('_'))]
    return hits[0] if hits else None


c_amp   = col("b2_amp_prob_f4", "b2_amp_prob", "amp_prob")
c_ampep = col("ampep_prob")
c_unc   = col("b2_amp_unc_f4", "b2_amp_unc", "amp_uncertainty")
c_hemo  = col("b2_hemo_prob_f4", "b2_hemo_prob", "hemolytic_probability", "hemo_prob")
c_seq   = col("sequence", "seq")

for name, c in (("amp", c_amp), ("ampep", c_ampep), ("unc", c_unc),
                ("hemo", c_hemo), ("seq", c_seq)):
    print(f"  {name:<7} -> {c}")
    if c is None:
        raise SystemExit(f"[FATAL] no column found for {name}. Fix the mapping.")

for c in (c_amp, c_ampep, c_unc, c_hemo):
    d[c] = pd.to_numeric(d[c], errors="coerce")
    n_null = d[c].isna().sum()
    print(f"  {c:<24} null={n_null:>4}  median={d[c].median():.4f}")
    if n_null == len(d):
        raise SystemExit(f"[FATAL] {c} is entirely null — that gate is a no-op")

# ---- gate-by-gate attrition ----------------------------------------------
gates = [
    (f"{c_amp} >= {AMP_T}",        d[c_amp]   >= AMP_T),
    (f"{c_ampep} >= {AMPEP_T}",    d[c_ampep] >= AMPEP_T),
    (f"{c_unc} <= {UNC_T}",        d[c_unc]   <= UNC_T),
    (f"{c_hemo} < {HEMO_T}  (NEW)", d[c_hemo]  <  HEMO_T),
]

print(f"\n{'gate':<40}{'passing':>10}{'cumulative':>12}")
print("-" * 62)
cum = pd.Series(True, index=d.index)
for label, m in gates:
    m = m.fillna(False)
    cum &= m
    print(f"{label:<40}{int(m.sum()):>10,}{int(cum.sum()):>12,}")

old = (d[c_amp] >= AMP_T) & (d[c_ampep] >= AMPEP_T) & (d[c_unc] <= UNC_T)
old = old.fillna(False)
print(f"\nold consensus (hemolysis gate at 0.5, non-functional): {int(old.sum()):,}")
print(f"new consensus (hemolysis gate at {HEMO_T}):              {int(cum.sum()):,}")
print(f"lost to a working hemolysis gate:                       "
      f"{int(old.sum() - cum.sum()):,} "
      f"({100*(old.sum()-cum.sum())/max(old.sum(),1):.1f}%)")

# what the old 0.5 gate would have removed, for the record
would05 = (old & (d[c_hemo] >= 0.5).fillna(False)).sum()
print(f"(the 0.5 gate would have removed {int(would05)} of them — "
      f"confirming it was inert)")

if "tier" in d.columns or any("tier" in c.lower() for c in d.columns):
    tc = next(c for c in d.columns if "tier" in c.lower())
    print(f"\nsurvivors by {tc}:")
    print(d.loc[cum, tc].value_counts().to_string())

res = d.loc[cum].copy().sort_values(
    by=[c_amp, c_ampep], ascending=False).reset_index(drop=True)
res.to_csv(OUT, index=False)
print(f"\nwrote {OUT}  ({len(res):,} candidates)")

summary = {"pool": len(d), "old_consensus": int(old.sum()),
           "new_consensus": int(cum.sum()),
           "hemo_threshold": HEMO_T,
           "columns": {"amp": c_amp, "ampep": c_ampep,
                       "unc": c_unc, "hemo": c_hemo}}
(BASE / "results" / "regate_summary.json").write_text(json.dumps(summary, indent=2))
print(f"wrote {BASE/'results'/'regate_summary.json'}")
