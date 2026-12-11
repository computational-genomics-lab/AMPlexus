# merge_cppsite3.py
import pandas as pd, re, subprocess
from pathlib import Path

DATADIR = Path(".")
VALID   = re.compile(r'^[ACDEFGHIKLMNPQRSTVWY]+$')

files = sorted(DATADIR.glob("CPPsite3*.csv"))
print("Files to merge:")
for f in files:
    print(f"  {f.name}")

# ── Load & combine ────────────────────────────────────────────────────────────
frames = []
for f in files:
    df = pd.read_csv(f, low_memory=False)
    frames.append(df)

combined = pd.concat(frames, ignore_index=True)
print(f"\nRaw combined      : {len(combined):,}")

# ── Rename key columns ────────────────────────────────────────────────────────
combined = combined.rename(columns={
    "Peptide Sequence" : "sequence",
    "Uptake Efficiency": "cpp_uptake_raw",
    "Chirality"        : "chirality",
    "Linearity"        : "linearity",
    "Length"           : "length",
    "Source of Peptide": "source",
    "Ionic State"      : "ionic_state",
})

combined["sequence"] = combined["sequence"].str.upper().str.strip()

# ── Filters ───────────────────────────────────────────────────────────────────
before = len(combined)
combined = combined.dropna(subset=["sequence"])
combined = combined[combined["sequence"].str.match(VALID)]   # 20 standard AAs only
combined = combined[combined["sequence"].str.len() >= 6]
combined = combined[combined["sequence"].str.len() <= 60]    # caps the 30+ file
combined = combined.drop_duplicates(subset="sequence")
print(f"After filters/dedup: {len(combined):,}  (dropped {before - len(combined):,})")

# ── Normalise Uptake → High / Medium / Low / Unknown ────────────────────────
def normalise_uptake(val):
    if pd.isna(val):
        return "Unknown"
    v = str(val).strip().lower()
    if v.startswith("high"):   return "High"
    if v.startswith("medium"): return "Medium"
    if v.startswith("low"):    return "Low"
    return "Unknown"

combined["cpp_uptake"] = combined["cpp_uptake_raw"].apply(normalise_uptake)
print("\nUptake distribution (normalised):")
print(combined["cpp_uptake"].value_counts().to_string())

# ── Chirality flag ────────────────────────────────────────────────────────────
combined["chirality"]   = combined["chirality"].fillna("L").str.strip()
combined["smiles_only"] = combined["chirality"].str.upper().isin(["D", "MIX"])
print(f"\nChirality breakdown:")
print(combined["chirality"].value_counts().to_string())
print(f"  → SMILES-track flagged: {combined['smiles_only'].sum()}")

# ── Linearity flag ────────────────────────────────────────────────────────────
combined["linearity"] = combined["linearity"].fillna("Linear").str.strip()
combined["is_cyclic"] = combined["linearity"].str.upper() == "CYCLIC"
print(f"\nLinearity breakdown:")
print(combined["linearity"].value_counts().to_string())

# ── cpp label ────────────────────────────────────────────────────────────────
combined["cpp"] = 1

# ── Save full annotated file ──────────────────────────────────────────────────
keep_cols = [
    "sequence", "cpp", "cpp_uptake",
    "chirality", "smiles_only",
    "linearity", "is_cyclic",
    "source", "ionic_state"
]
out = combined[keep_cols]
out.to_csv("cppsite3_parsed.csv", index=False)
print(f"\n✅ Saved → cppsite3_parsed.csv  ({len(out):,} sequences)")

# ── Write FASTA for CD-HIT ────────────────────────────────────────────────────
with open("cppsite3_clean.fasta", "w") as fh:
    for i, row in out.iterrows():
        fh.write(f">cpp_{i}\n{row['sequence']}\n")
print(f"✅ Saved → cppsite3_clean.fasta")

# ── CD-HIT 90% dedup ──────────────────────────────────────────────────────────
print("\nRunning CD-HIT 90%...")
subprocess.run([
    "cd-hit", "-i", "cppsite3_clean.fasta",
    "-o", "cppsite3_dedup90.fasta",
    "-c", "0.90", "-n", "5",
    "-M", "4000", "-T", "4", "-d", "0"
], check=True)

# ── Final count ───────────────────────────────────────────────────────────────
from Bio import SeqIO
final_seqs = list(SeqIO.parse("cppsite3_dedup90.fasta", "fasta"))
print(f"\n{'─'*45}")
print(f"Raw combined        : {before:>6,}")
print(f"After filter/dedup  : {len(out):>6,}")
print(f"After CD-HIT 90%    : {len(final_seqs):>6,}  ← training set")
print(f"{'─'*45}")
print(f"Uptake breakdown in final set:")

# Map dedup sequences back to get uptake distribution
dedup_seqs = {str(r.seq) for r in final_seqs}
final_df = out[out["sequence"].isin(dedup_seqs)]
print(final_df["cpp_uptake"].value_counts().to_string())
print(f"\nSMILES-flagged in final: {final_df['smiles_only'].sum()}")
print(f"Cyclic in final        : {final_df['is_cyclic'].sum()}")
