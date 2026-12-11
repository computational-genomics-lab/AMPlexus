import requests, time, re
from pathlib import Path

OUTDIR = Path(".")
BASE   = "https://rest.uniprot.org/uniprotkb/search"

# ── Corrected UniProt REST API v2 query syntax ───────────────────────────────
QUERY = (
    "reviewed:true "
    "AND (length:[10 TO 60]) "
    "NOT keyword:KW-0929 "               # Antimicrobial
    "NOT keyword:KW-0044 "               # Antibiotic
    "NOT keyword:KW-0042 "               # Antifungal
    "NOT protein_name:defensin "
    "NOT protein_name:bacteriocin "
    "NOT protein_name:cathelicidin "
    "NOT protein_name:magainin "
    "NOT protein_name:cecropin "
    "NOT protein_name:nisin "
    "NOT protein_name:dermaseptin "
    "NOT protein_name:thanatin "
    "NOT protein_name:protegrin "
    "NOT protein_name:antimicrobial"
)

params = {"query": QUERY, "format": "fasta", "size": 500}

print("Querying UniProt SwissProt REST API v2...")

# ── Test query first with size=1 ─────────────────────────────────────────────
test = requests.get(BASE, params={**params, "size": 1}, timeout=30)
if test.status_code != 200:
    print(f"ERROR {test.status_code}: {test.text[:300]}")
    raise SystemExit("Fix query before proceeding")
print(f"Query OK — status 200\n")

all_seqs, cursor, batch = [], None, 0

while True:
    if cursor:
        params["cursor"] = cursor

    r = requests.get(BASE, params=params, timeout=60)
    r.raise_for_status()

    text = r.text.strip()
    if not text:
        break

    entries = [e for e in text.split(">") if e.strip()]
    all_seqs.extend(entries)
    batch += 1
    print(f"  Batch {batch:>3} | sequences so far: {len(all_seqs):>6}", end="\r")

    link = r.headers.get("Link", "")
    m    = re.search(r'cursor=([^&> "]+)', link)
    if not m:
        break

    cursor = m.group(1)
    time.sleep(0.25)

    if len(all_seqs) >= 60_000:
        print(f"\nCap reached at 60,000")
        break

print(f"\n\nTotal raw entries pulled: {len(all_seqs):,}")

raw = OUTDIR / "uniprot_neg_raw.fasta"
with open(raw, "w") as fh:
    for e in all_seqs:
        fh.write(f">{e.strip()}\n")

print(f"Saved → {raw}  ({raw.stat().st_size/1024:.0f} KB)")
