import pandas as pd, subprocess, re
from Bio import SeqIO
from pathlib import Path

BASE    = Path("~/AMP_peptide_testing_model").expanduser()
VALID   = re.compile(r'^[ACDEFGHIKLMNPQRSTVWY]+$')
frames  = []

# ── 1. AMP positives ──────────────────────────────────────────────────────────
amp_fasta = BASE / "AMP_positives/processed/all_amp_positives_dedup90.fasta"
amp_seqs  = [str(r.seq) for r in SeqIO.parse(amp_fasta, "fasta")]
df_amp    = pd.DataFrame({"sequence": amp_seqs, "amp": 1, "cpp": -1, "hemolytic": -1})
print(f"AMP positives      : {len(df_amp):>6,}")
frames.append(df_amp)

# ── 2. CPP positives ──────────────────────────────────────────────────────────
cpp_fasta = BASE / "CPP/cppsite/cppsite3_dedup90.fasta"
cpp_seqs  = [str(r.seq) for r in SeqIO.parse(cpp_fasta, "fasta")]
df_cpp    = pd.DataFrame({"sequence": cpp_seqs, "amp": -1, "cpp": 1, "hemolytic": -1})
print(f"CPP positives      : {len(df_cpp):>6,}")
frames.append(df_cpp)

# ── 3. Hemolytic dataset ──────────────────────────────────────────────────────
hemo_csv = BASE / "Hemolytic/hemolytic_dedup90.csv"
df_hemo  = pd.read_csv(hemo_csv)
print(f"Hemolytic columns  : {df_hemo.columns.tolist()}")
# rename whatever the label column is called
label_col = [c for c in df_hemo.columns if c not in ["sequence"]][0]
df_hemo   = df_hemo.rename(columns={label_col: "hemolytic"})
df_hemo["amp"] = -1
df_hemo["cpp"] = -1
df_hemo = df_hemo[["sequence", "amp", "cpp", "hemolytic"]]
print(f"Hemolytic set      : {len(df_hemo):>6,}  "
      f"({int(df_hemo['hemolytic'].sum())} hemo / "
      f"{int((df_hemo['hemolytic']==0).sum())} non-hemo)")
frames.append(df_hemo)

# ── 4. Negatives ──────────────────────────────────────────────────────────────
neg_csv = BASE / "Negatives/uniprot_negatives_final.csv"
df_neg  = pd.read_csv(neg_csv)[["sequence", "amp", "cpp", "hemolytic"]]
print(f"Negatives          : {len(df_neg):>6,}")
frames.append(df_neg)

# ── Combine ───────────────────────────────────────────────────────────────────
combined = pd.concat(frames, ignore_index=True)
print(f"\nRaw combined       : {len(combined):>6,}")

combined["sequence"] = combined["sequence"].str.upper().str.strip()
combined = combined[combined["sequence"].str.match(VALID)]
combined = combined[combined["sequence"].str.len().between(6, 60)]
print(f"After AA filter    : {len(combined):>6,}")

# keep row with most known labels when same sequence appears in multiple sources
combined["known"] = (combined[["amp","cpp","hemolytic"]] != -1).sum(axis=1)
combined = combined.sort_values("known", ascending=False)
combined = combined.drop_duplicates(subset="sequence", keep="first")
combined = combined.drop(columns="known").reset_index(drop=True)
print(f"After exact dedup  : {len(combined):>6,}")

# ── Write FASTA for CD-HIT ────────────────────────────────────────────────────
with open("unified_prededup.fasta", "w") as fh:
    for i, row in combined.iterrows():
        fh.write(f">seq_{i}\n{row['sequence']}\n")

print("\nRunning CD-HIT 90% cross-dataset dedup...")
subprocess.run([
    "cd-hit", "-i", "unified_prededup.fasta",
    "-o", "unified_dedup90.fasta",
    "-c", "0.90", "-n", "5",
    "-M", "8000", "-T", "4", "-d", "0"
], check=True)

# ── Map survivors back ────────────────────────────────────────────────────────
surviving = {str(r.seq) for r in SeqIO.parse("unified_dedup90.fasta", "fasta")}
final = combined[combined["sequence"].isin(surviving)].copy().reset_index(drop=True)
final.to_csv("amplexus_training_unified.csv", index=False)

# ── Report ────────────────────────────────────────────────────────────────────
print(f"\n{'═'*50}")
print(f"  FINAL UNIFIED TRAINING SET")
print(f"{'═'*50}")
print(f"  Total sequences       : {len(final):,}")
print(f"{'─'*50}")
print(f"  AMP head")
print(f"    Positive  (amp=1)   : {(final['amp']==1).sum():,}")
print(f"    Negative  (amp=0)   : {(final['amp']==0).sum():,}")
print(f"    Masked    (amp=-1)  : {(final['amp']==-1).sum():,}")
print(f"  CPP head")
print(f"    Positive  (cpp=1)   : {(final['cpp']==1).sum():,}")
print(f"    Negative  (cpp=0)   : {(final['cpp']==0).sum():,}")
print(f"    Masked    (cpp=-1)  : {(final['cpp']==-1).sum():,}")
print(f"  Hemolytic head")
print(f"    Positive  (hem=1)   : {(final['hemolytic']==1).sum():,}")
print(f"    Negative  (hem=0)   : {(final['hemolytic']==0).sum():,}")
print(f"    Masked    (hem=-1)  : {(final['hemolytic']==-1).sum():,}")
print(f"{'═'*50}")
print(f"  Saved → amplexus_training_unified.csv")
