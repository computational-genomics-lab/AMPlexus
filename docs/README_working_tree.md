# AMPlexus 🧬

**A**ntimicrobial-peptide **M**ulti-expert **PLEX**us — a unified, multi-task
framework for **AMP / non-AMP** classification that fuses the modelling
philosophies of four published systems into a single network, and predicts
**cell-penetrating** and **haemolytic** properties as coupled auxiliary tasks.

> A *plexus* is a network of intersecting branches. AMPlexus runs four expert
> branches in parallel and lets a learned gate decide how much to trust each one
> for every individual peptide.

---

## Why this design

The request was to *integrate* the strengths of deep-AMPpred, PeptiVerse, PyAMPA,
and tAMPer for the core job of deciding **is this peptide a real AMP or not**,
trained on experimentally validated AMP / CPP / haemolytic data. AMPlexus does
that by giving each lineage its own "expert" and fusing them:

| Expert | Lineage it draws on | What it contributes |
|---|---|---|
| **LanguageExpert** | deep-AMPpred | ESM-2 embeddings → Conv1d → BiGRU → `DualGateAttention` |
| **ChemExpert** | PeptiVerse | SMILES (ChemBERTa) embeddings → handles **non-canonical** residues |
| **PhysioExpert** | PyAMPA | 33 interpretable physicochemical descriptors (charge, amphipathicity, Boman, composition) |
| **TopoExpert** | tAMPer | 8 structural / helical proxies (helix propensity, hydropathy roughness) |

A learned **`PlexusGate`** assigns per-peptide reliability weights across the four
experts (softmax routing), so the fusion is adaptive rather than a fixed concat.
Three task heads (AMP / CPP / haemolytic) share the fused trunk — **multi-task
coupling** lets the AMP decision benefit from CPP and haemolysis labels.

### Deliberately distinct from the originals
- The attention block is a custom **`DualGateAttention`** (single-pass channel ×
  content gate), **not** CBAM.
- Fusion is a custom **`PlexusGate`** (per-sample expert routing), **not** a plain
  concat-MLP or a diffusion/VAE pipeline.
- Uncertainty uses **Monte-Carlo dropout predictive entropy**, implemented
  in-house (a different mechanism from PeptiVerse's ensemble/conformal approach).
- All class names, signatures, feature definitions, and training logic are
  original to this package.

---

## Install

```bash
pip install -r requirements.txt   # torch, numpy, peptides
```

`transformers` is optional. Without it (or with `force_fallback=True`), AMPlexus
uses a **deterministic hashed-k-mer** embedder so everything still runs offline.

## 30-second demo (no downloads)

```bash
python scripts/run_demo.py
```

This builds the model, trains briefly on a **synthetic** toy set, prints held-out
metrics, and classifies reference peptides with uncertainty + expert-gate
read-outs. The synthetic set only exercises the plumbing — see the next section
for real training.

## Train on real, experimentally validated data

1. Download the sources (each under its own licence).

   **AMP positives — three databases** (verified 2026-08-25 against
   `AMP_positives/processed/merge_amp_pool_report.txt`):

   | Database | Subset | Input | Unique after exact dedup | % of input |
   |---|---|---|---|---|
   | DRAMP 4.0 | Antibacterial | 10,868 | 10,868 | 46.9% |
   | DBAASP v3 | Full | 9,010 | 5,078 | 38.9% |
   | APD6 | Natural | 3,307 | 1,229 | 14.3% |
   | **Total** | | **23,161** | **17,175** | |

   17,175 → CD-HIT 90% → **8,567** sequences. Mean length 28.8 aa, range 11–149.

   > **CAMPR4, dbAMP and AMPDB are NOT in the training corpus.** A six-database
   > cleaning pipeline exists at `New_AMP_positives/clean/` (34,949 sequences)
   > but did not train the model of record: it contains 68.6% of the model's
   > training positives versus 93.7% for the three-database pool. Treat it as
   > unused until deliberately adopted.

   - **AMP negatives:** length-matched UniProt non-secreted fragments
   - **CPP:** CPPsite 3.0 positives; MLCPP 2.0 independent set held out
   - **Haemolytic:** Hemolytik 2.0 + HemoPI, 90% identity deduplicated

   Drop the files into `data/` using the filenames in `data/DATA_SOURCES.txt`.

2. Build rows as `(sequence, amp, cpp, hemolytic)` tuples (use `-1` for any label
   a record doesn't have — the loss masks it out), then:

   ```python
   from amplexus import build_default
   from amplexus.data import PeptideRecordSet, make_loader, split_rows
   from amplexus.train import TrainConfig, train

   model, seq_emb, chem_emb = build_default(force_fallback=False)  # real ESM-2/ChemBERTa
   train_rows, val_rows, _ = split_rows(rows)
   tr = make_loader(PeptideRecordSet(train_rows, seq_emb, chem_emb))
   va = make_loader(PeptideRecordSet(val_rows, seq_emb, chem_emb), shuffle=False)
   train(model, tr, va, TrainConfig(epochs=30, device="cpu"))
   ```

   > The model of record was trained CPU-only (80 cores, no GPU), 30 epochs,
   > best checkpoint at epoch 11.

   > For publication-grade evaluation, replace the random `split_rows` with a
   > **CD-HIT identity-clustered split** (≤0.4 identity) so test peptides aren't
   > near-duplicates of training ones.

### Three things the demo path does not do — and you must

1. **Exclude held-out benchmarks before splitting.** Gabere-Noble 2017 and
   CPP924 were compiled from the same public repositories used here. Measured
   overlap with the training corpus: **1,260 of 2,097 Gabere positives (60.1%)**
   and **399 of 460 CPP924 positives (86.7%)**, with **zero negatives** leaking
   in either. Benchmark contamination in this field is one-sided by construction
   — positives come from shared databases, negatives are synthesised per
   benchmark. Filter both benchmarks out of the corpus *before* the split, not
   after, or copies survive in val and test.

2. **Apply `pos_weight` per task, not just to the AMP head.** At 3.8% hemolysis
   prevalence, unweighted BCE correctly learns to predict negative almost
   everywhere: the head reaches AUROC 0.964 with F1 = 0.000 at threshold 0.5.
   The ranking is fine; the default cutoff is unusable. Calibrate on validation
   by max-MCC and report on test.

3. **Set CD-HIT's `-l 4`.** The default of 10 silently discards every sequence
   ≤ 10 aa. This removed 1,125 sequences from one corpus build before it was
   caught, 930 of them short DBAASP peptides.

## Inference

```python
from amplexus import AMPlexusPredictor
pred = AMPlexusPredictor(model, seq_emb, chem_emb)

for r in pred.classify("GIGKFLHSAKKFGKAFVGEIMNS"):
    print(r.verdict)            # e.g. "AMP (high-confidence, p=0.94) | cell-penetrating, likely non-haemolytic"
    print(r.amp_probability, r.amp_uncertainty)
    print(r.cpp_probability, r.hemolytic_probability)
    print(r.expert_weights)     # which branch drove this call
```

For non-canonical peptides, pass explicit SMILES:
`pred.classify(seqs, smiles=[...])`.

---

## Layout

```
amplexus/
├── amplexus/
│   ├── features.py     # PhysioExpert + TopoExpert descriptor extraction
│   ├── embeddings.py   # ESM-2 / ChemBERTa wrappers (+ deterministic fallback)
│   ├── model.py        # experts, DualGateAttention, PlexusGate, multi-task heads, MC-dropout
│   ├── data.py         # dataset, masked multi-label collation, splits
│   ├── train.py        # masked multi-task BCE loop + AUC/acc eval
│   ├── predict.py      # high-level predictor with uncertainty + gate inspection
│   └── databases.py    # registry of experimentally validated sources + synthetic fallback
├── scripts/run_demo.py
├── config.yaml
├── requirements.txt
└── data/DATA_SOURCES.txt
```

## Scope & honesty

The bundled demo trains on synthetic data purely to verify the pipeline; its
predictions on real peptides are **not** meaningful until you train on the real
databases above. AMPlexus is a research scaffold, not a validated diagnostic.

Two limits of the trained model that are measured, not assumed:

- **Generalisation to novel families is weak.** On decontaminated Gabere-Noble,
  AUROC is 0.8535 on the matched stratum (≥40% identity to a training sequence)
  versus 0.7432 on the novel stratum. The 95% CIs do not overlap. Removing the
  ESM-2 LanguageExpert *improves* novel-stratum AUROC by 0.084 — per-residue
  protein-language representations encode motifs that transfer when a homolog
  exists and misfire when none does.
- **The classifiers carry no information inside a biophysically constrained
  generation envelope.** Random peptides matched to a generator's charge and
  hydrophobic-moment envelope are indistinguishable from generated candidates:
  amPEPpy separates them at AUROC 0.4699 (95% CI 0.4332–0.5065). If you use
  AMPlexus to rank constrained-generator output, include envelope-matched random
  controls or the ranking cannot be shown to add anything over the constraints.

Full record, including artifact hashes and every correction with dates, in
`RESULTS_FROZEN.md`.

## License

MIT (your own code). Each downloaded database remains under its **own** licence —
review and comply before use or redistribution.
