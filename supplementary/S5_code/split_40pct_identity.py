"""
CD-HIT 40% identity clustering → train/val/test split.
Assigns entire clusters to one split to prevent data leakage.
Target: 70% train / 15% val / 15% test
"""
import subprocess, random, pandas as pd
from pathlib import Path
from collections import defaultdict

random.seed(42)

# ── Step 1: CD-HIT at 40% identity ───────────────────────────────────────────
print("Running CD-HIT 40% identity clustering...")
subprocess.run([
    "cd-hit", "-i", "unified_prededup.fasta",
    "-o", "clusters_40pct.fasta",
    "-c", "0.40", "-n", "2",
    "-M", "8000", "-T", "4", "-d", "0"
], check=True)

# ── Step 2: Parse cluster file ────────────────────────────────────────────────
clusters = defaultdict(list)
current  = None

with open("clusters_40pct.fasta.clstr") as fh:
    for line in fh:
        line = line.strip()
        if line.startswith(">Cluster"):
            current = line
        else:
            # extract sequence id: >seq_12345...
            import re
            m = re.search(r'>seq_(\d+)', line)
            if m:
                clusters[current].append(int(m.group(1)))

print(f"Total clusters at 40% identity: {len(clusters):,}")

# ── Step 3: Assign clusters to splits ────────────────────────────────────────
cluster_ids = list(clusters.keys())
random.shuffle(cluster_ids)

n        = len(cluster_ids)
n_train  = int(n * 0.70)
n_val    = int(n * 0.15)

train_clusters = set(cluster_ids[:n_train])
val_clusters   = set(cluster_ids[n_train:n_train+n_val])
test_clusters  = set(cluster_ids[n_train+n_val:])

# ── Step 4: Map sequence indices to splits ────────────────────────────────────
seq_split = {}
for cid, members in clusters.items():
    if cid in train_clusters:   split = "train"
    elif cid in val_clusters:   split = "val"
    else:                       split = "test"
    for idx in members:
        seq_split[idx] = split

# ── Step 5: Load unified CSV and assign splits ────────────────────────────────
df = pd.read_csv("amplexus_training_unified.csv")
df["split"] = df.index.map(lambda i: seq_split.get(i, "train"))

train = df[df["split"]=="train"].drop(columns="split")
val   = df[df["split"]=="val"].drop(columns="split")
test  = df[df["split"]=="test"].drop(columns="split")

train.to_csv("train.csv", index=False)
val.to_csv("val.csv",     index=False)
test.to_csv("test.csv",   index=False)

# ── Report ────────────────────────────────────────────────────────────────────
print(f"\n{'═'*50}")
print(f"  TRAIN / VAL / TEST SPLIT (40% identity)")
print(f"{'═'*50}")
for name, s in [("TRAIN", train), ("VAL", val), ("TEST", test)]:
    print(f"\n  {name}  ({len(s):,} sequences)")
    print(f"    AMP  pos={( s['amp']==1).sum():,}  neg={(s['amp']==0).sum():,}  masked={(s['amp']==-1).sum():,}")
    print(f"    CPP  pos={(s['cpp']==1).sum():,}  neg={(s['cpp']==0).sum():,}  masked={(s['cpp']==-1).sum():,}")
    print(f"    Hemo pos={(s['hemolytic']==1).sum():,}  neg={(s['hemolytic']==0).sum():,}  masked={(s['hemolytic']==-1).sum():,}")
print(f"\n{'═'*50}")
print(f"  Saved → train.csv / val.csv / test.csv")
