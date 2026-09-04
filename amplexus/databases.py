"""
amplexus.databases
==================
Registry of the experimentally validated sources AMPlexus is meant to train on,
plus a tiny synthetic fallback so the pipeline can be exercised end-to-end with
no downloads.

Nothing here scrapes automatically: each entry records the canonical home page
and the expected local filename so a user can fetch the data under each project's
own licence and drop it into ``data/``. The loaders in ``amplexus.data`` then read
whatever is present.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    task: str            # 'amp' | 'cpp' | 'hemolytic'
    name: str
    homepage: str
    local_file: str      # expected filename under data/
    note: str


# Curated, experimentally backed resources. Versions reflect releases current as
# of the project date; update local_file to match whatever you download.
REGISTRY: tuple[Source, ...] = (
    # ---- antimicrobial activity -------------------------------------------------
    Source("dramp", "amp", "DRAMP 4.0",
           "http://dramp.cpu-bioinfor.org/",
           "dramp_amp.fasta",
           "Clinical-translation AMP repository; use general + patent sets as positives."),
    Source("dbamp", "amp", "dbAMP 3.0",
           "https://awi.cgu.edu.tw/dbAMP/",
           "dbamp_amp.fasta",
           "Experimentally verified AMPs with activity annotations."),
    Source("dbaasp", "amp", "DBAASP v3",
           "https://dbaasp.org/",
           "dbaasp_amp.csv",
           "Activity + structure + MIC values; rich source of true positives."),
    Source("apd3", "amp", "APD3",
           "https://aps.unmc.edu/",
           "apd3_amp.fasta",
           "Manually curated natural AMPs."),
    Source("uniprot_neg", "amp", "UniProt non-AMP background",
           "https://www.uniprot.org/",
           "uniprot_negatives.fasta",
           "Length-matched non-secreted proteins, fragmented to peptides, as negatives."),

    # ---- cell-penetrating peptides ---------------------------------------------
    Source("cppsite", "cpp", "CPPsite 2.0",
           "https://webs.iiitd.edu.in/raghava/cppsite/",
           "cppsite_cpp.csv",
           "Experimentally validated cell-penetrating peptides."),

    # ---- haemolytic activity ----------------------------------------------------
    Source("hemopi", "hemolytic", "HemoPI",
           "https://webs.iiitd.edu.in/raghava/hemopi/",
           "hemopi.csv",
           "Haemolytic vs non-haemolytic peptides with HC50 where available."),
    Source("dbaasp_hemo", "hemolytic", "DBAASP haemolysis subset",
           "https://dbaasp.org/",
           "dbaasp_hemolysis.csv",
           "Haemolytic activity records; threshold HC50<100uM to label positive."),
)


def sources_for(task: str) -> list[Source]:
    return [s for s in REGISTRY if s.task == task]


def describe() -> str:
    lines = ["AMPlexus training sources (download under each licence into data/):", ""]
    for task in ("amp", "cpp", "hemolytic"):
        lines.append(f"[{task.upper()}]")
        for s in sources_for(task):
            lines.append(f"  - {s.name:<28} {s.homepage}")
            lines.append(f"      file: data/{s.local_file}  | {s.note}")
        lines.append("")
    return "\n".join(lines)


# --- synthetic fallback ------------------------------------------------------
def synthetic_dataset(n_per_class: int = 300, seed: int = 7):
    """
    Generate a labelled toy set so train/predict run offline.

    Positives are biased toward cationic, amphipathic motifs (K/R/L/W rich), which
    is roughly how real AMPs look; negatives are drawn from a flat amino-acid
    distribution. This is ONLY for smoke-testing the plumbing -- never for any
    scientific claim.
    """
    import random

    rng = random.Random(seed)
    cationic_pool = "KRLWAFIV" * 3 + "KR"
    flat_pool = "ACDEFGHIKLMNPQRSTVWY"

    rows = []  # (sequence, amp, cpp, hemolytic)
    for _ in range(n_per_class):
        L = rng.randint(12, 35)
        pos = "".join(rng.choice(cationic_pool) for _ in range(L))
        # CPP / haemolytic labels loosely correlated with composition, with noise.
        cpp = int(sum(c in "RK" for c in pos) / L > 0.25) ^ (rng.random() < 0.1)
        hemo = int(sum(c in "FWLIV" for c in pos) / L > 0.45) ^ (rng.random() < 0.1)
        rows.append((pos, 1, cpp, hemo))

        Ln = rng.randint(12, 35)
        neg = "".join(rng.choice(flat_pool) for _ in range(Ln))
        rows.append((neg, 0, int(rng.random() < 0.1), int(rng.random() < 0.1)))

    rng.shuffle(rows)
    return rows
