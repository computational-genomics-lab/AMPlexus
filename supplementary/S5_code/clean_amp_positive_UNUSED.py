#!/usr/bin/env python3
"""
clean_amp_positive.py
=====================
Build a clean, training-ready AMP (antibacterial) POSITIVE dataset from six raw
peptide database exports.

Cleaning rules (agreed with user):
  1. Residue filter : keep ONLY the standard 20 amino acids  ACDEFGHIKLMNPQRSTVWY
                      -> automatically removes ambiguous residues (X,B,Z,J,U,O),
                         D-amino acids written lowercase, and any chemically
                         modified / lipidated peptides that contain digits,
                         dashes, brackets, etc. (e.g. CAMPR4 "C8R-C8R2KK").
  2. Length filter  : NONE (keep all lengths).
  3. Deduplication  : exact-sequence dedup WITHIN each database.
  4. Output schema  : id,sequence,label   (label = 1  -> AMP positive)
  5. Unified set    : one row per UNIQUE sequence across all six DBs;
                      'source_db' column lists every database it came from.

CD-HIT is intentionally NOT run here — do that afterwards on the outputs.

Usage:
    python clean_amp_positive.py --in ./raw --out ./clean
Dependencies:
    pip install pandas openpyxl
"""

import argparse
import os
import re
import sys
import pandas as pd

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

# Map each raw input file -> the cleaned output file name.
FILES = {
    "AMPDB_RAW_peptides.xlsx":                  "AMPDB_clean.csv",
    "APD6_RAW_peptides.xlsx":                   "APD6_clean.csv",
    "CAMPR4_RAW_peptides.csv":                  "CAMPR4_clean.csv",
    "DBAASP_RAW_peptides.xlsx":                 "DBAASP_clean.csv",
    "dbAMP_Antibacterial_RAW_peptides.xlsx":    "dbAMP_clean.csv",
    "DRAMP4_RAW_peptides_antibacterial.xlsx":   "DRAMP4_clean.csv",
}

# Short, stable tag per database (used for generated IDs + source_db column).
DB_TAG = {
    "AMPDB_RAW_peptides.xlsx":                  "AMPDB",
    "APD6_RAW_peptides.xlsx":                   "APD6",
    "CAMPR4_RAW_peptides.csv":                  "CAMPR4",
    "DBAASP_RAW_peptides.xlsx":                 "DBAASP",
    "dbAMP_Antibacterial_RAW_peptides.xlsx":    "dbAMP",
    "DRAMP4_RAW_peptides_antibacterial.xlsx":   "DRAMP4",
}

# The 20 standard amino acids. Anything outside this alphabet is rejected.
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
VALID_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

# Candidate column names that hold the peptide sequence, ordered by preference.
# (CAMPR4 misspells it as "Seqence"; different DBs use different headers.)
SEQ_NAME_HINTS = [
    "sequence", "seqence", "seq", "peptide", "peptidesequence",
    "amino acid sequence", "aa sequence", "amino_acid_sequence",
]

# Candidate column names that hold a native identifier.
ID_NAME_HINTS = [
    "id", "camp_id", "dramp_id", "dbamp_id", "apd_id", "accession",
    "entry", "name", "uniprot", "dbaasp id", "peptide id", "peptide_id",
]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _norm(col: str) -> str:
    """Normalise a column header for fuzzy matching."""
    return re.sub(r"[^a-z0-9]", "", str(col).strip().lower())


def _read_delimited(path: str) -> pd.DataFrame:
    """
    Read a text table, sniffing tab vs comma vs semicolon and tolerating
    non-UTF-8 files. Excel/Windows exports often contain bytes like 0xA0
    (non-breaking space) that are not valid UTF-8, so we fall back to cp1252.
    """
    # Sniff the delimiter from the header (latin-1 never raises on any byte).
    with open(path, "r", encoding="latin-1") as fh:
        head = fh.readline()
    if head.count("\t") >= head.count(",") and "\t" in head:
        sep = "\t"
    elif head.count(";") > head.count(","):
        sep = ";"
    else:
        sep = ","

    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False,
                               skipinitialspace=True, sep=sep,
                               engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    # Last resort: replace undecodable bytes rather than crash.
    return pd.read_csv(path, dtype=str, keep_default_na=False,
                       skipinitialspace=True, sep=sep, engine="python",
                       encoding="latin-1", encoding_errors="replace")


def load_table(path: str) -> pd.DataFrame:
    """
    Read a table into a DataFrame (all columns as strings).

    The file extension is NOT trusted — some database exports carry an .xlsx
    extension while really being legacy .xls, an HTML table, or delimited text
    (this is why openpyxl raised 'File is not a zip file'). We sniff the leading
    bytes and route to the correct reader.
    """
    with open(path, "rb") as fh:
        magic = fh.read(8)

    # Real .xlsx / .xlsm are ZIP archives -> "PK\x03\x04".
    if magic[:4] == b"PK\x03\x04":
        return pd.read_excel(path, dtype=str, engine="openpyxl").fillna("")

    # Legacy .xls (OLE2 compound file) -> D0 CF 11 E0 A1 B1 1A E1.
    if magic[:8] == b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1":
        return pd.read_excel(path, dtype=str, engine="xlrd").fillna("")

    # Otherwise it's text. Decide HTML vs delimited by the first non-blank char.
    with open(path, "r", errors="replace") as fh:
        sample = fh.read(4096).lstrip().lower()

    if sample.startswith("<") or "<table" in sample or "<html" in sample:
        # HTML table export (common for APD-style web dumps).
        tables = pd.read_html(path, flavor="lxml")
        if not tables:
            raise RuntimeError(f"No HTML table found in {path}")
        return tables[0].astype(str).fillna("")

    # Plain CSV/TSV that happens to carry a spreadsheet extension.
    return _read_delimited(path)


def pick_sequence_column(df: pd.DataFrame) -> str:
    """
    Choose the column containing peptide sequences.
    1) match a known header hint; else
    2) fall back to the column whose cells look most like AA sequences.
    """
    norm_cols = {_norm(c): c for c in df.columns}

    for hint in SEQ_NAME_HINTS:
        if hint in norm_cols:
            return norm_cols[hint]

    # Fallback: score every column by fraction of "amino-acid-like" cells.
    best_col, best_score = None, 0.0
    aa_like = re.compile(r"^[A-Za-z]{3,}$")
    for col in df.columns:
        vals = df[col].astype(str).str.strip()
        vals = vals[vals != ""]
        if len(vals) == 0:
            continue
        hits = vals.apply(lambda s: bool(aa_like.match(s)) and
                          sum(ch.upper() in STANDARD_AA for ch in s) / len(s) > 0.8)
        score = hits.mean()
        if score > best_score:
            best_col, best_score = col, score
    if best_col is None:
        raise RuntimeError("Could not identify a sequence column.")
    return best_col


def pick_id_column(df: pd.DataFrame):
    """Return the best native ID column, or None if there isn't one."""
    norm_cols = {_norm(c): c for c in df.columns}
    for hint in ID_NAME_HINTS:
        if hint in norm_cols:
            return norm_cols[hint]
    return None


def clean_sequence(raw: str) -> str:
    """Strip whitespace/gaps and uppercase. Returns '' if nothing usable."""
    if raw is None:
        return ""
    s = re.sub(r"\s+", "", str(raw))       # remove all whitespace
    s = s.replace("-", "").replace("*", "")  # drop gap / stop symbols
    return s.upper()


# ----------------------------------------------------------------------
# Core per-database cleaning
# ----------------------------------------------------------------------

def clean_database(path: str, tag: str) -> pd.DataFrame:
    """
    Returns a cleaned DataFrame with columns: id, sequence, label.
    Dedup is exact-sequence within this database (keep first occurrence).
    """
    df = load_table(path)
    seq_col = pick_sequence_column(df)
    id_col = pick_id_column(df)

    rows, seen = [], set()
    kept = dropped_bad = dropped_dup = 0

    for i, row in df.iterrows():
        seq = clean_sequence(row[seq_col])

        # Rule 1: standard-20 only (drops ambiguous + modified peptides).
        if not seq or not VALID_RE.match(seq):
            dropped_bad += 1
            continue

        # Rule 3: exact-sequence dedup within the DB.
        if seq in seen:
            dropped_dup += 1
            continue
        seen.add(seq)

        native_id = str(row[id_col]).strip() if id_col else ""
        pep_id = native_id if native_id else f"{tag}_{i+1}"
        rows.append({"id": pep_id, "sequence": seq, "label": 1})
        kept += 1

    print(f"  [{tag}] seq col='{seq_col}'  id col='{id_col}'  "
          f"kept={kept}  dropped(non-standard/modified)={dropped_bad}  "
          f"dropped(dup)={dropped_dup}")
    return pd.DataFrame(rows, columns=["id", "sequence", "label"])


# ----------------------------------------------------------------------
# Unified positive set
# ----------------------------------------------------------------------

def build_unified(per_db: dict) -> pd.DataFrame:
    """
    One row per unique sequence across all DBs.
    Columns: id, sequence, label, source_db (semicolon-separated DB list).
    """
    seq_to_sources = {}
    for tag, df in per_db.items():
        for seq in df["sequence"]:
            seq_to_sources.setdefault(seq, [])
            if tag not in seq_to_sources[seq]:
                seq_to_sources[seq].append(tag)

    rows = []
    for n, (seq, sources) in enumerate(seq_to_sources.items(), start=1):
        rows.append({
            "id": f"AMP_{n:06d}",
            "sequence": seq,
            "label": 1,
            "source_db": ";".join(sources),
        })
    return pd.DataFrame(rows, columns=["id", "sequence", "label", "source_db"])


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Clean AMP positive datasets.")
    ap.add_argument("--in", dest="indir", default=".",
                    help="folder containing the six raw files")
    ap.add_argument("--out", dest="outdir", default="./clean",
                    help="folder for cleaned CSV outputs")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    per_db = {}

    for fname, outname in FILES.items():
        path = os.path.join(args.indir, fname)
        if not os.path.exists(path):
            print(f"  !! missing: {path} — skipped", file=sys.stderr)
            continue
        tag = DB_TAG[fname]
        print(f"Processing {fname} ...")
        cleaned = clean_database(path, tag)
        out_path = os.path.join(args.outdir, outname)
        cleaned.to_csv(out_path, index=False)
        per_db[tag] = cleaned
        print(f"  -> wrote {out_path}  ({len(cleaned)} sequences)\n")

    unified = build_unified(per_db)
    uni_path = os.path.join(args.outdir, "AMP_positive_unified.csv")
    unified.to_csv(uni_path, index=False)

    total_before = sum(len(d) for d in per_db.values())
    print("=" * 60)
    print(f"Per-DB unique total : {total_before}")
    print(f"Unified unique total: {len(unified)}  "
          f"(removed {total_before - len(unified)} cross-DB duplicates)")
    print(f"-> wrote {uni_path}")


if __name__ == "__main__":
    main()
