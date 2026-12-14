import subprocess, re
import pandas as pd
from Bio import SeqIO
from pathlib import Path

VALID   = re.compile(r'^[ACDEFGHIKLMNPQRSTVWY]+$')
AMP_HDR = re.compile(
    r'antimicrobial|defensin|bacteriocin|cathelicidin|magainin|'
    r'cecropin|protegrin|thanatin|nisin|dermaseptin|temporin',
    re.IGNORECASE
)

records = []
for rec in SeqIO.parse("uniprot_neg_raw.fasta", "fasta"):
    seq = str(rec.seq).upper()
    if not (10 <= len(seq) <= 60):       continue
    if not VALID.match(seq):             continue
    if AMP_HDR.search(rec.description):  continue
    records.append(seq)

print(f"After header/length/AA filters : {len(records):,}")

records = list(dict.fromkeys(records))
print(f"After exact dedup              : {len(records):,}")

with open("uniprot_neg_clean.fasta", "w") as fh:
    for i, seq in enumerate(records):
        fh.write(f">neg_{i}\n{seq}\n")

print("\nRunning CD-HIT 90%...")
subprocess.run([
    "cd-hit", "-i", "uniprot_neg_clean.fasta",
    "-o", "uniprot_neg_dedup90.fasta",
    "-c", "0.90", "-n", "5",
    "-M", "8000", "-T", "4", "-d", "0"
], check=True)

final = [str(r.seq) for r in SeqIO.parse("uniprot_neg_dedup90.fasta", "fasta")]
df = pd.DataFrame({
    "sequence"  : final,
    "amp"       : 0,
    "cpp"       : 0,
    "hemolytic" : 0,
})
df.to_csv("uniprot_negatives_final.csv", index=False)

print(f"\n{'─'*45}")
print(f"After filters/dedup  : {len(records):,}")
print(f"After CD-HIT 90%     : {len(final):,}  ← negative training set")
print(f"{'─'*45}")
print(f"Saved → uniprot_negatives_final.csv")
