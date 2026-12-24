<div align="center">

# AMPlexus

### Antimicrobial Multi-Property **Plexus**

**A multi-expert deep-learning framework that predicts antimicrobial activity, cell-penetrating capacity and haemolytic risk from a single peptide sequence — with calibrated uncertainty and per-expert attribution for every call.**

<br>

![Status](https://img.shields.io/badge/status-research%20preview-orange)
![Model](https://img.shields.io/badge/model%20of%20record-B2%20·%20LOCKED-blue)
![Python](https://img.shields.io/badge/python-3.8-3776AB)
![Hardware](https://img.shields.io/badge/hardware-CPU--only%20OK-success)
![License](https://img.shields.io/badge/code-MIT-green)

<br>

*Structural Biology & Bioinformatics Division · CSIR–Indian Institute of Chemical Biology, Kolkata*

</div>

---

> ### ⚠️ Read this before you trust a number
>
> AMPlexus works well on peptides that **resemble something in its training set**, and markedly less well on genuinely novel scaffolds. This is not a caveat buried in a limitations section — it is the central scientific finding of the project, it is quantified in [§5](#5-performance--what-the-model-actually-learned), and it determines what the tool should and should not be used for.
>
> Candidates produced by the generation pipeline are **in silico only** and unvalidated until assayed.

---

## Table of contents

| | |
|---|---|
| **[1 · What this is](#1--what-this-is)** | The problem, and why a plexus |
| **[2 · How it works](#2--how-it-works)** | Architecture, fusion, uncertainty |
| **[3 · Quick start](#3--quick-start)** | Score your first peptide in 5 minutes |
| **[4 · Step-by-step guides](#4--step-by-step-guides)** | Scoring · generation · retraining |
| **[5 · Performance](#5--performance--what-the-model-actually-learned)** | Honest numbers, decontaminated |
| **[6 · Repository layout](#6--repository-layout)** | Where everything lives |
| **[7 · Data & provenance](#7--data--provenance)** | Corpora, labels, splits |
| **[8 · The synthesis batch](#8--the-synthesis-batch-v4)** | 19 candidates, three arms |
| **[9 · Gotchas](#9--gotchas-that-cost-us-weeks)** | Mistakes already made, so you don't |
| **[10 · Limitations](#10--known-limitations)** | Stated plainly |
| **[11 · Reproducibility](#11--reproducibility--artifact-register)** | Hashes, locks, ledger |
| **[12 · Roadmap](#12--roadmap--open-items)** | What's still open |
| **[13 · Citing & licence](#13--citing--licence)** | |

---

## 1 · What this is

Antimicrobial resistance causes roughly **1.27 million deaths per year** and is projected to reach 10 million annually by 2050. Deep learning can triage peptide libraries far faster than the bench can — but only if it answers the right question.

**"Is this peptide antimicrobial?" is the wrong question on its own.** A haemolytic AMP kills bacteria and red blood cells alike; it is not a drug. Whether a peptide can cross a membrane determines whether it reaches an intracellular target at all. Viability needs three predictions, not one.

A survey of the field found four strong tools that *between them* cover that space, and none that covers it alone:

| Tool | Strength | Critical gap |
|---|---|---|
| **deep-AMPpred** (2025) | 13-label multi-activity AMP on an ESM-2 backbone | No CPP or haemolysis module; no uncertainty |
| **PeptiVerse** (2026) | 8 biophysical properties, non-canonical residues, UQ | No AMP binary classifier |
| **PyAMPA** (2024) | Dedicated CPP + haemolysis + toxicity; wet-lab validated | No protein language model; no multi-task coupling |
| **tAMPer** (2024) | Structure-aware GNN; best published haemolysis F1 | Haemolysis/toxicity only |

**AMPlexus is not an ensemble of these four.** It is one network in which each tool's *modelling philosophy* becomes an expert branch, and a learned gate decides — per peptide — how much to trust each branch. A plexus is a network of intersecting branches; the name is the design.

### What you get back from one call

```
AMP (high-confidence, p=0.94) | cell-penetrating | likely non-haemolytic
├─ amp_probability      0.94    ± 0.04  (MC-dropout entropy over 20 passes)
├─ cpp_probability      0.71
├─ hemolytic_probability 0.11   (threshold 0.140 — see §9)
└─ expert_weights       {lang: 0.52, chem: 0.18, physio: 0.19, topo: 0.11}
```

That last line is the part other tools don't give you: **which branch drove this call.** It is also what made the project's headline finding measurable at all.

---

## 2 · How it works

### 2.1 The four experts

Four encoders read the same peptide through four different lenses, in parallel.

```
                    ┌──────────────────────────────────────────────────┐
  "GIGKFLHSAKKF…" ──┤                                                  │
                    │  ① LanguageExpert   ESM-2 650M per-residue       │
                    │     (FROZEN)        Conv1d → BiGRU → DualGate    │──┐
                    │                                                  │  │
                    │  ② ChemExpert       ChemBERTa-77M over SMILES    │──┤
                    │     (FROZEN)        MLP → LayerNorm              │  │
                    │                                                  │  │
                    │  ③ PhysioExpert     33 physicochemical features  │──┤
                    │                     MLP → LayerNorm              │  │
                    │                                                  │  │
                    │  ④ TopoExpert       8 helical / topology proxies │──┤
                    │                     MLP → LayerNorm              │  │
                    └──────────────────────────────────────────────────┘  │
                                                                          ▼
                                                      ┌───────────────────────────┐
                                                      │  PlexusGate               │
                                                      │  per-sample softmax over  │
                                                      │  the four latents → Σ w·z │
                                                      └─────────────┬─────────────┘
                                                                    │
                                        ┌───────────────────────────┼───────────────────────────┐
                                        ▼                           ▼                           ▼
                                   ╔═════════╗                 ╔═════════╗                 ╔═════════╗
                                   ║  AMP    ║                 ║  CPP    ║                 ║  HEMO   ║
                                   ║  head   ║                 ║  head   ║                 ║  head   ║
                                   ╚════╤════╝                 ╚════╤════╝                 ╚════╤════╝
                                        └───────────────────────────┼───────────────────────────┘
                                                                    ▼
                                            MC-dropout × 20  →  probability + uncertainty
```

| Expert | Input | Architecture | Lineage |
|---|---|---|---|
| **LanguageExpert** | `esm2_t33_650M_UR50D` per-residue states, 1280-dim, float16 cached | Conv1d → BiGRU → DualGateAttention | deep-AMPpred |
| **ChemExpert** | SMILES via `DeepChem/ChemBERTa-77M-MLM` | MLP → LayerNorm | PeptiVerse |
| **PhysioExpert** | 33 descriptors (charge, µH, instability, aliphatic, Boman, pI, AA composition) | MLP → LayerNorm | PyAMPA |
| **TopoExpert** | 8 helical / hydropathy-roughness proxies | MLP → LayerNorm | tAMPer |

The **ChemExpert exists specifically so non-canonical residues stay representable** — the sequence path assumes the 20-letter alphabet, the SMILES path does not.

### 2.2 Three design decisions, and why

<details>
<summary><b>A learned gate rather than concatenation</b></summary>

<br>

Concatenating four expert vectors into an MLP forces one fixed weighting across every peptide. A per-sample softmax gate lets the model down-weight an expert on inputs where that expert is unreliable — and because the weights sum to one, they are directly readable as "which branch drove this call." That readability is what made the ablation in §5 possible.

</details>

<details>
<summary><b>Multi-task rather than three separate models</b></summary>

<br>

Antimicrobial activity, cell penetration and haemolysis all turn on how a peptide meets a lipid bilayer. Training them jointly forces the shared trunk to encode that physics.

The catch: no database labels all three properties on the same sequences. DRAMP knows nothing about cell penetration; CPPsite knows nothing about haemolysis. AMPlexus resolves this with a **masked multi-task loss** — every record carries three labels, and any label the source does not supply is set to `-1`, contributing zero gradient:

```python
amp = 1 / 0 / -1      cpp = 1 / 0 / -1      hemolytic = 1 / 0 / -1      # -1 = masked

L_total = 1.0 × L_amp  +  0.4 × L_cpp  +  0.4 × L_hemolytic

def masked_bce(pred, target):
    mask = (target != -1).float()
    loss = F.binary_cross_entropy(pred, target.float().clamp(0, 1), reduction='none')
    return (loss * mask).sum() / mask.sum().clamp(min=1)
```

**State this plainly in any write-up:** each head only ever sees its own labelled subset. The heads are coupled through the shared trunk, *not* through shared supervision. The model does not "learn haemolysis from the AMP data."

</details>

<details>
<summary><b>Frozen language models</b></summary>

<br>

ESM-2 650M and ChemBERTa are fixed feature extractors. Only the projection heads, the gate and the classification heads train — **~180,000 parameters total.** This is what makes CPU-only training feasible, and what makes per-residue embeddings cacheable to disk instead of recomputed every epoch.

</details>

### 2.3 Uncertainty

Monte-Carlo dropout predictive entropy: dropout stays active at inference and the forward pass is repeated — **20 passes routinely, 50 in benchmarking.** The spread across passes is reported as `b2_amp_unc`.

The measured **MC-dropout noise floor is ≈ 0.002 AUROC**, established three independent ways. That floor is what licenses treating the 0.055–0.084 ablation effects in §5 as real signal rather than sampling noise.

---

## 3 · Quick start

### Prerequisites

| | Minimum | Notes |
|---|---|---|
| Python | 3.8 | Conda environment named `amplexus` |
| RAM | 8 GB | 32 GB to hold the full embedding cache in memory |
| Disk | ~8 GB | ESM-2 frozen cache alone is ~2.9 GB |
| GPU | **not required** | Reference host is CPU-only (80 cores, 944 GB RAM) |
| CD-HIT | 4.7 | Needed for dedup, splits and novelty enforcement |

### Install

```bash
git clone https://github.com/dasdeepbendu12-dev/AMPlexus.git
cd AMPlexus

conda create -n amplexus python=3.8 -y
conda activate amplexus
pip install -r requirements.txt            # torch, transformers, biopython, peptides, pandas, scikit-learn==1.3.2

# HemoPI-2 must be quarantined — it needs scikit-learn 1.3.1 and will
# silently downgrade the shared user-site used by amplexus and amPEPpy.
conda create -n hemopi2 python=3.8 -y      # invoke later as: conda run -n hemopi2
```

> **Three rules on the reference host, every single time:**
> ```bash
> python3 script.py                 # `python` resolves to Python 2
> PYTHONPATH=. python3 script.py    # run from the project root
> PYTHONNOUSERSITE=1                # pinned inside the hemopi2 env
> ```

### Score a peptide

```python
from amplexus import AMPlexusPredictor, load_b2_full

model = load_b2_full("amplexus/checkpoints/best_model_b2.pt.LOCKED")
pred  = AMPlexusPredictor(model)

for r in pred.classify("GIGKFLHSAKKFGKAFVGEIMNS"):       # Magainin II
    print(r.verdict)
    print(r.amp_probability, r.amp_uncertainty)
    print(r.cpp_probability, r.hemolytic_probability)
    print(r.expert_weights)
```

**Sanity check:** Magainin II should score ≈ 0.995 on the AMP head. If it doesn't, your checkpoint or cache is wrong — stop and check before interpreting anything else.

### Score a FASTA file

```bash
PYTHONPATH=. python3 pipeline/score_candidates.py \
    --input       my_peptides.fasta \
    --checkpoint  amplexus/checkpoints/best_model_b2.pt.LOCKED \
    --auto_extend_cache \
    --output      results/my_scores.csv
```

`--auto_extend_cache` embeds any sequence missing from the ESM-2 cache into the **overlay** cache. Budget roughly **8 minutes per 60 sequences** on CPU.

---

## 4 · Step-by-step guides

### 4.1 — Workflow A · Score known peptides

```mermaid
flowchart LR
    A["FASTA / CSV<br>of peptides"] --> B{"In ESM-2<br>cache?"}
    B -- no --> C["extend_cache_with_novel.py<br><i>overlay, ~8 min / 60 seqs</i>"]
    B -- yes --> D["4-expert B2 inference<br>20 MC-dropout passes"]
    C --> D
    D --> E["amp · cpp · hemo probabilities<br>+ uncertainty + gate weights"]
    E --> F["scores.csv"]
```

| Step | Command | Check before moving on |
|---|---|---|
| **1** | Put sequences in a FASTA (uppercase, 20-letter alphabet only) | Non-standard residues will be silently dropped by the validity regex |
| **2** | `PYTHONPATH=. python3 scripts/extend_cache_with_novel.py --input my.fasta` | Script asserts the **frozen cache SHA-256 is unchanged** before writing. If that assertion trips, stop. |
| **3** | `PYTHONPATH=. python3 pipeline/score_candidates.py --input my.fasta --auto_extend_cache -o out.csv` | Confirm the expert-name tuple has **length 4** — `load_b2_full()` asserts this |
| **4** | Read `amp_prob`, `b2_amp_unc`, `expert_weights` | A pool-wide `amp_prob` above ~0.9 with uncertainty ~0.06 is the three-expert bug, not good peptides (see §9) |

> **Interpretation rule.** Before you trust a score, ask whether the peptide has a ≥40 % identity relative in the training pool. If it does, you are in the *matched* regime (AUROC 0.85). If it doesn't, you are in the *novel* regime (AUROC 0.74). One `cd-hit-2d` run answers this in under a minute.

---

### 4.2 — Workflow B · Generate de novo candidates

This is the wet-lab track. Four stages, one wrapper.

```mermaid
flowchart TD
    S1["<b>Stage 1 · Generate</b><br>constrained_generator.py<br>templated amphipathic helix, heptad bias, T=0.7"] --> G{"7 biophysical<br>hard gates"}
    G -- "~0.19 % pass" --> S2["<b>Stage 2 · Novelty</b><br>cd-hit-2d -c 0.40 -n 2 -l 4<br>vs 8,567 training AMPs"]
    G -. "~87 % rejected<br>on net charge" .-> X["discarded"]
    S2 -- "~17 % novel" --> S3["<b>Stage 3 · Score</b><br>4-expert B2 + amPEPpy<br>(two independent mechanisms)"]
    S3 --> S4["<b>Stage 4 · Rerank + tier</b><br>consensus gate → Cys tiering"]
    S4 --> OUT["tiered.csv → synthesis batch"]
```

**One command:**

```bash
nohup bash run_amp_pipeline.sh --seed 42 --n_target 10000 --auto_extend_cache \
  > results/batches/logs/run_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

Every run stamps seed, timestamp and git hash into `PROVENANCE.txt`.

<details>
<summary><b>Stage 1 gates in full</b> — all must pass simultaneously</summary>

<br>

| Gate | Constraint (v4) | Why |
|---|---|---|
| Length | 5–20 residues *(v3 used 12–30)* | PI requested ≤ 20; synthesizable |
| Homopolymer runs | ≤ 4 identical | Kills `KKKK…` / `YYYY…` artifacts |
| Cysteine count | **0 or ≥ 2** — single Cys rejected | Added after 19 single-Cys candidates caused synthesis chemistry problems |
| Net charge @ pH 7.4 | +3.0 to +8.0 | Cationic AMP signature |
| Instability index | **< 40** (Guruprasad 1990) | **The hard gate** — deterministic arithmetic, not a model prediction |
| Aliphatic index | ≥ 50 (Ikai 1980) | Helix-stability proxy |
| Hydrophobic moment µH | ≥ 0.4 @ 100° (Eisenberg) | Amphipathicity |

**Pass rates are low by design.** The v3 reference run (seed 42, T = 0.7) passed **0.186 %** of samples → 3,728 unique survivors, with charge dominating rejections at ~87 %.

Shortening the length band makes this *worse*: a 5–30 residue run produced 56.4 % charge rejections, because short peptides cannot reach +3.0 net charge without becoming polylysine.

</details>

<details>
<summary><b>Stage 3 consensus gate</b> — and why these two classifiers</summary>

<br>

| Criterion | Threshold | Rationale |
|---|---|---|
| B2 AMP probability (4-expert) | ≥ 0.80 | Primary signal |
| amPEPpy probability | ≥ 0.65 | Independent validator, different mechanism |
| MC-dropout uncertainty | ≤ 0.35 | Pool mean is 0.421; the legacy 0.08 was calibrated against the *defective* three-expert scorer |
| Cysteine count | 0 | No capping chemistry or disulfide ambiguity at synthesis |

Final ranking: `rerank_score = (b2_amp_prob + ampep_prob) / 2`

**Requiring two models to agree only means something if they read different things — so that was tested, not assumed.** OLS of each classifier's output on sequence composition across 626 candidates (all VIF < 2.1):

| Predictor | B2 4-expert β (p) | amPEPpy β (p) |
|---|---|---|
| **Tryptophan fraction** | **+1.640** (p < 1e-11) | +0.215 (p = 0.155) |
| Hydrophobic fraction | +0.013 (p = 0.920) | −0.010 (p = 0.909) |
| **Arg + Lys fraction** | +0.514 (p = 0.099) | **−1.856** (p < 1e-18) |
| **Net charge** | −0.019 (p = 0.162) | **+0.066** (p < 1e-13) |
| Length | −0.013 (p = 0.001) | −0.014 (p < 1e-6) |

**B2 reads tryptophan and ignores charge. amPEPpy reads charge and ignores tryptophan.** Spearman ρ between them across 626 candidates is 0.218. Requiring both to agree is a genuinely two-mechanism criterion, not one criterion measured twice.

</details>

<details>
<summary><b>Why the haemolysis head is NOT a generation gate</b></summary>

<br>

The haemolytic head reaches internal AUROC **0.9643**, but collapses to **0.61–0.71** on an external 833-sequence DBAASP set. Youden's J is unstable across strata (0.10–0.32) — applying the two J* values to an 89-candidate pool flagged either **84/89** or **15/89**. A 5.6-fold swing from thresholds fitted to the same dataset.

Melittin, the canonical haemolytic peptide, scores 0.4223 and is a **false negative at every candidate threshold.**

The head is demoted from synthesis gate to **reported covariate**. HemoPI-2 is used externally instead. This is the same matched→novel degradation seen in the AMP head — two heads, one failure mode.

</details>

---

### 4.3 — Workflow C · Rebuild the corpus and retrain

> Only do this deliberately. **B2 is locked** (`chmod 444`, `.LOCKED` suffix) and no architectural work is in scope until manuscript submission.

| Step | Script | Output |
|---|---|---|
| 0 | `parse_dbaasp.py` | `dbaasp_amp_sequences.fasta` — 9,010 · `dbaasp_hemolytic_labeled.csv` — 6,569. **Run first**: steps 1 and 4 both read it |
| 1 | `merge_amp_pool.py` + `cd-hit -c 0.90 -n 5 -l 4` | `all_amp_positives_dedup90.fasta` — 8,567 |
| 2 | `merge_cppsite3.py` | `cppsite3_dedup90.fasta` — 1,346 |
| 3 | `download_uniprot_negatives.py` → `clean_negatives.py` | `uniprot_negatives_final.csv` — 8,495 |
| 4 | `parse_hemolytik2.py` → `merge_hemolytic_sets.py` | `hemolytic_dedup90.csv` — 2,221. **Mostly not HC50-derived**: 16 rows carry an explicit HC50; see `supplementary/README.md` |
| 5 | `build_unified_dataset.py` | `amplexus_training_unified.csv` — **18,913** (see Build lineage below) |
| 6 | **`exclude_benchmarks.py`** | Removes Gabere + CPP924 leakage — **do not skip** |
| 7 | `cd-hit -c 0.40 -n 2 -l 4` → `split_40pct_identity.py` | `train.csv` / `val.csv` / `test.csv` |
| 8 | `PYTHONPATH=. python3 -m amplexus.train --config config.yaml` | new checkpoint |

**Before step 8, verify `config.yaml` has `force_fallback: false`.** If it is still `true`, all 60 epochs run on deterministic k-mer fallback embeddings instead of real ESM-2 — and the weights are scientifically meaningless.

| Parameter | Value |
|---|---|
| Epochs | 60, cosine schedule *(best checkpoint was epoch 11)* |
| Learning rate | 2e-3 — drop to 5e-4 if val AMP AUROC < 0.85 by epoch 10 |
| Batch size | 32 |
| Early stopping | patience 8, on validation AMP AUROC |
| Trainable params | ~180 K (both PLMs frozen) |

> **Before assuming new training data will help, run one `cd-hit-2d -c 0.40` against the existing training positives.** It answers "how many genuinely new families does this add?" in under a minute. We learned this the expensive way — see §9.

---

## 5 · Performance — and what the model actually learned

All external numbers are on **decontaminated strata** (leaked benchmark sequences removed) unless marked otherwise.

| Measurement | AUROC | 95 % CI | AUPRC |
|---|---|---|---|
| Internal test, AMP head | **0.9549** | — | — |
| Gabere full set *(contaminated)* | 0.8898 | — | — |
| Gabere full set *(clean)* | 0.8299 | — | 0.5257 |
| **Gabere matched stratum** *(clean)* | **0.8535** | [0.8352, 0.8715] | 0.5832 |
| **Gabere novel stratum** *(clean)* | **0.7432** | [0.6984, 0.7836] | 0.3668 |
| CPP924 *(clean)* | 0.8875 | [0.8175, 0.9456] | — |

The matched and novel confidence intervals **do not overlap** (0.8352 > 0.7836). The generalisation gap is statistically solid on decontaminated data.

> **Three numbers that are not three attempts at one number.** Internal test 0.9549, validation 0.9492 and the ablation pipeline's 0.9279 come from three different measurement pipelines. **Quote 0.9549 as the internal test figure of record** and never cross-compare internal with external metrics.
>
> Likewise: contaminated and decontaminated results are comparable **on AUROC only**. Removing leaked positives dropped Gabere positive prevalence from 15.23 % to 6.69 %, so AUPRC, F1 and MCC must never be tabulated side by side across the two.

### 5.1 The headline finding — a sign flip

Each expert was removed at inference and the AUROC change measured on both strata, with 50 MC passes and 2,000 paired stratified bootstrap iterations.

| Expert removed | Δ matched | 95 % CI | Δ novel | 95 % CI |
|---|---|---|---|---|
| **language** | **−0.055** | [−0.074, −0.037] | **+0.084** | [+0.039, +0.132] |
| physio | −0.024 | [−0.031, −0.017] | −0.008 | [−0.015, −0.001] |
| topo | −0.004 | [−0.005, −0.002] | −0.002 | [−0.003, +0.000] |
| chem | −0.001 | [−0.002, −0.001] | +0.001 | [+0.000, +0.003] |

**Removing the LanguageExpert degrades matched-stratum performance and *improves* novel-stratum performance.** Same expert, opposite signs, both significant, both 25–40× the MC-dropout noise floor.

ESM-2 per-residue representations encode **homology-transferable sequence motifs**: they transfer when a homolog exists in training, and misfire when none does.

A second, independent measurement agrees. Scoring 1,260 exactly-leaked Gabere positives against 653 clean positives on the same 7,412 shared negatives gives a **memorisation gap of +0.0623 AUROC** [+0.0430, +0.0822] — with the two groups covariate-matched on length, charge, hydrophobic moment and charge density (all |Cohen's d| ≤ 0.16), ruling out the "leaked positives are easier peptides" confound. Ablating the LanguageExpert closes 40 % of that gap.

The **PhysioExpert is the only expert significantly negative on both strata**, and removing it *widens* the memorisation gap. Physicochemical descriptors act as a homology-invariant floor.

### 5.2 The pre-committed stopping decision

A kill criterion was fixed **before** training: if decontaminated Gabere novel-stratum AUROC fell below **0.77**, the result would be declared null and no further architectural iteration attempted.

It did (0.7432), and it was. Path X — no B3, no retraining — has held since.

> **State this precisely.** The novel CI upper bound is 0.7836, which *exceeds* 0.77. The correct phrasing is *"the stopping decision was taken on the pre-committed point estimate"* — **not** *"the model failed the threshold."*
>
> The language-ablated variant reaches 0.827 on novel, above the threshold. Adopting it would mean selecting a configuration on the held-out benchmark. **The four-expert B2 remains the model of record; the ablation is a mechanistic result, not a model recommendation.**

### 5.3 Why it was not retrained on better-labelled data

Two retraining attempts (B3-v1, B3-v2) folded in a MIC-graded DBAASP set, benchmark exclusion, per-task `pos_weight` and inverse-cluster-size weighting. Both were **worse**:

| Model | Clean-Gabere novel AUROC | Δ vs B2 |
|---|---|---|
| **B2** | **0.7432** | *(reference)* |
| B3-v1 | 0.6498 | −0.0934 |
| B3-v2 | 0.6542 | −0.0890 |

Root cause is **coverage, not label quality**: of 7,126 MIC-graded positives, **97.9 % were already homologous to B2 training at ≥ 40 % identity**, leaving only **152 genuinely novel families (2.1 %)**. Novel-stratum generalisation is by definition a coverage problem; better labels on families the model already knows cannot fix it.

---

## 6 · Repository layout

```
AMPlexus/
├── amplexus/                          ── core package (~985 lines)
│   ├── model.py                       DualGateAttention · 4 experts · PlexusGate · heads
│   ├── features.py                    DescriptorEngine — 33 physio + 8 topo features
│   ├── embeddings.py                  SequenceEmbedder (ESM-2 + k-mer fallback), ChemEmbedder
│   ├── data.py                        PeptideRecordSet, masked multi-label collation
│   ├── train.py                       Masked multi-task BCE loop, cosine LR, early stopping
│   ├── predict.py                     AMPlexusPredictor — uncertainty + gate read-out
│   ├── databases.py                   Source registry
│   ├── checkpoints/
│   │   ├── best_model_b2.pt.LOCKED    ★ MODEL OF RECORD — chmod 444, epoch 11
│   │   ├── best_model_b3.pt           rejected; retained for future potency work only
│   │   └── best_model_b3v2.pt         rejected
│   └── data/
│       ├── esm2_residue_cache.pt      frozen, 39,709 seqs, ~2.9 GB — SHA-256 verified
│       └── esm2_residue_cache_generated.pt   overlay, 12,041 seqs
│
├── pipeline/                          ── de novo generation track
│   ├── constrained_generator.py       Stage 1 — biophysical rejection sampling
│   ├── score_candidates.py            Stage 3 — 4-expert B2 + amPEPpy
│   └── rerank_candidates.py           Stage 4 — consensus rank + Cys tiering
├── run_amp_pipeline.sh                wrapper; stamps PROVENANCE.txt per run
│
├── scripts/
│   ├── extend_cache_with_novel.py     ESM-2 overlay extension (asserts frozen SHA)
│   ├── exclude_benchmarks.py          ★ run BEFORE splitting
│   ├── split_40pct_identity.py        cluster-stratified 70/15/15
│   └── run_demo.py                    end-to-end smoke test
│
├── AMP_positives/processed/           8,567 AMP+ · merge_amp_pool_report.txt
├── CPP/ · Hemolytic/ · Negatives/     per-head corpora
├── unified/                           train.csv · val.csv · test.csv
├── test_sets/                         gabere_noble_2017.fasta · cpp924.csv · mlcpp2_independent.csv
│                                      ⚠ NEVER train on these
├── results/
│   ├── batches/                       per-run outputs + logs + PROVENANCE.txt
│   └── amr_batch_v4_shortpool.csv     ★ synthesis batch of record — 19 candidates
│
├── RESULTS_FROZEN.md                  ★ append-only ledger — hashes, corrections, pre-registrations
└── config.yaml                        hyperparameters · force_fallback toggle
```

---

## 7 · Data & provenance

### 7.1 AMP positives — **three** databases, not six

| Database | Subset | Raw | Cross-DB dupes removed | Unique | % of input |
|---|---|---|---|---|---|
| DRAMP 4.0 | Antibacterial | 10,868 | 0 *(loaded first)* | 10,868 | 46.9 % |
| DBAASP v3 | Full | 9,010 | 3,932 | 5,078 | 38.9 % |
| APD6 | Natural | 3,307 | 2,054 | 1,229 | 14.3 % |
| **Total** | | **23,161** | | **17,175** | **100 %** |

→ CD-HIT at 90 % identity → **8,567 AMP positives** (50.1 % removed as near-duplicates). Mean length 28.8 aa, range 11–149 aa.

> **Correction carried forward.** Earlier documentation claimed six databases and that the CPP head trained on CPP924. **Both were wrong.** Three databases were used; CPP924 is a held-out benchmark never trained on. Verified against the server 2026-08-25.
>
> A six-database pipeline exists at `New_AMP_positives/clean/` (34,949 sequences) but **never trained the model of record** — the three-database pool contains 93.7 % of B2's training positives, the six-database pool only 68.6 %. Documented sampling bias; effect uncharacterised.

### 7.2 The other three components

| Component | Sequences | Labels | Negative-class quality |
|---|---|---|---|
> **Pool size vs class size.** The figures below in *italics* are the pool files.
> The **bold** figures are the classes as they exist in the corpus that trained
> B2, counted 2026-12-11. They are not the same and the difference is not yet
> fully traced. Quote the bold figures for anything about the model.

| Component | Pool | **In the corpus** | Labels | Negative-class quality |
|---|---|---|---|---|
| **AMP positives** | *8,567* | **7,073** | `amp=1` | Annotation-driven: a database records it as an AMP. 6,627 are in both; 1,940 pool-only; 446 corpus-only. |
| **AMP negatives** | *8,495* | **8,908** | `amp=0, cpp=0, hemo=0` | ⚠️ **Annotation-derived.** UniProt SwissProt, 10–60 aa, AMP keywords excluded, non-secreted, length-matched. A sequence is "non-antimicrobial" because nothing says it *is*. **All three label columns are `0`, not `-1`**, so these untested sequences also served as CPP and haemolysis negatives. Composition is **8,479 UniProt + 429 synthetic** (the subset below), not 8,495 + 413: 13 of the 8,495 pool rows never enter the corpus and 3 enter with a different label, one of them (`LNLKALLAVAKKIL`) as an AMP *positive*. |
| **AMP negatives — synthetic** | — | **429** | `amp=0, cpp=0, hemo=0` | Constructed, not downloaded: poly-X runs, dipeptide repeats and scrambled AMPs, added 2026-06-10 to remove a poly-Ser false positive. Declared here for the first time. |
| **CPP positives** | *1,346* | **1,084** | `amp=-1, cpp=1, hemo=-1` | Experimentally validated uptake. 1,063 in both; 283 pool-only. |
| **CPP negatives** | — | **8,909** | `cpp=0` | ⚠️ **Weakest component.** CPPsite 3.0 has no negative class. 8,479 of 8,909 (**95.17 %**) are unannotated UniProt sequences; of the other 430, 429 are the synthetic subset above and one is an AMP positive carrying a measured CPP negative. Read CPP head performance as a measure of *that* task. |
| **Haemolytic positives** | *544 measured* | **453** | `hemo=1` | Measured: `HC50 < 100 µM`. 388 of the 453 trace to the measured table. |
| **Haemolytic negatives** | *1,677 measured* | **10,769** | `hemo=0` | ⚠️ **Measured minority.** Only **1,509 of 10,769 (14.0 %)** were ever tested; the remaining 9,260 are the untested UniProt set carrying `hemo=0`. An earlier version of this README called this the only head measured on both sides. That is not true of this corpus. |

**Correction.** The claim that the haemolytic set is the one component not
relying on absence of annotation has been withdrawn. Every negative class in
this corpus is annotation-derived, with a measured subset inside the haemolysis
negatives. The envelope-discrimination result in §10 is the measured consequence
of that weakness, and it is uniform across the three heads rather than specific
to AMP.

**The AMP negative-class weakness has a direct consequence**, quantified in §10: inside a cationic amphipathic envelope, the classifier has never been asked to discriminate — and does not.

### 7.3 The 40 % identity split — the single most important step

Every AMP paper using a random train/test split overstates its performance, because near-identical peptides bleed across the boundary and the test set measures recall of memorised families rather than generalisation.

```bash
cd-hit -i amplexus_training_unified.csv -o clustered_40pct.fasta -c 0.40 -n 2 -l 4 -d 0
python3 split_40pct_identity.py          # 70/15/15, cluster-stratified
```

| Split | Total | AMP+ | AMP− | CPP+ | CPP− | Hemo+ | Hemo− |
|---|---|---|---|---|---|---|---|
| TRAIN | **13,478** | 5,206 | 6,062 | 853 | 6,062 | 326 | 7,468 |
| VAL | **2,643** | 852 | 1,447 | 101 | 1,447 | 66 | 1,661 |
| TEST | **2,792** | 1,015 | 1,399 | 130 | 1,400 | 61 | 1,640 |
| **Total** | **18,913** | 7,073 | 8,908 | 1,084 | 8,909 | 453 | 10,769 |

All six classes are listed, because a four-column version does not sum to the
split totals: the masked rows account for the remainder. Counted 2026-12-11.

### Build lineage — three corpora exist, only one trained B2

| Build | Unified rows | Split | Status |
|---|---|---|---|
| Phase-5, June 2026 | 17,777 | 12,533 / 2,618 / 2,626 | **superseded**; no files remain |
| v3, 2026-06-10 | **18,913** | **13,478 / 2,643 / 2,792** | **this is B2's corpus** |
| 2026-06-12 | 21,239 | train_v3 / val_v3 / test_v3 | apparently abandoned; B2's residue cache holds 18,913 |

The v3 rebuild added 429 synthetic hard negatives (299 composition-matched
shuffles, 100 single-residue runs, 30 period-2 repeats; enumerated in
`supplementary/S1_data_we_created/synthetic_hard_negatives.csv`), 88 haemolysis positives
recovered from the source file, 65 parsed from DRAMP's `general_amps.xlsx`, 4
relabelled at 200 µM, 10 literature joint-labelled seeds and 22 AMP+CPP joint
labels. Haemolysis positives went 296 → 453. 634 of the 1,136 added rows are
not yet traced to a source. Earlier versions of this README published the
Phase-5 figures; `docs/RESULTS_FROZEN.md` has carried the v3 figures throughout.

**Clusters, not sequences, are assigned** — no test peptide has a ≥ 40 % identity neighbour in training. Total clusters: 2,970, average size **6.2 sequences**. That average is the evidence the split is doing real work.

**The same 40 % threshold is used in three further places, deliberately:** to define the matched/novel benchmark strata, to enforce novelty on generated candidates, and to measure family overlap between datasets. One threshold throughout means *"novel"* carries the same meaning everywhere in this project.

### 7.4 Benchmark contamination — found after the fact

| Benchmark | Positives leaked | Negatives leaked | Where they landed |
|---|---|---|---|
| Gabere-Noble 2017 | **1,260 of 2,097 (60.1 %)** | 0 | 803 train · 164 val · 173 test |
| CPP924 | **399 of 460 (86.7 %)** | 0 | — |

57 sequences are hard label conflicts — `amp=0` in training, positive in Gabere.

The contamination is **one-sided by construction**: benchmark positives come from shared public databases, while benchmark negatives are synthesised or UniProt-derived per benchmark. **Published AUROCs on these benchmarks are inflated across the whole field by memorisation of the positive class** — this is not a defect specific to this model.

Fix: `exclude_benchmarks.py` now runs before splitting. B2 predates the fix, so it is **re-evaluated on decontaminated strata rather than retrained.**

---

## 8 · The synthesis batch (v4)

**`results/amr_batch_v4_shortpool.csv` — 19 de novo candidates, 16–20 residues, all cysteine-free and linear (`T1_linear`).** Merged from five generation runs across seeds 42/43 and length bands 12–19, 12–20, 5–20; deduplicated by exact sequence match; 0 duplicates found.

**Assay panel:** *E. coli* ATCC 25922 · *S. aureus* ATCC 29213 · *K. pneumoniae* BAA-1705 (KPC, MDR) · *A. baumannii* BAA-1605 (MDR) · *P. aeruginosa* ATCC 27853.

### 8.1 Tryptophan arms — and where tryptophan actually enters

> **Correcting a common misreading: generation was NOT conditioned on tryptophan.** No generator gate references W. Tryptophan enters *after* generation, as the variable on which the batch is stratified.

The reason is the regression in §4.2: B2 selects on tryptophan (β = +1.640) and is **indifferent to charge** (p = 0.99). Tryptophan drives insertion into lipid bilayers — and that insertion is **not selective for bacterial membranes over mammalian ones.** So the model may be selecting a haemolytic liability rather than antimicrobial activity. A ranked shortlist cannot tell these apart. A covariate-matched arm design can.

| Arm | f_W band | n | Trp fraction | Net charge | Length | Instability | B2 prob | amPEPpy |
|---|---|---|---|---|---|---|---|---|
| **lowW** | ≤ 0.05 | 4 | 0.000 | ~3.5 | 19.0 | ~27 | 0.931 | 0.707 |
| **mid** | 0.05–0.10 | 5 | 0.0577 | ~3.7 | 17.6 | ~28 | 0.940 | 0.703 |
| **highW** | ≥ 0.10 | 10 | 0.121 | ~3.8 | 18.7 | ~29 | 0.949 | 0.734 |

**The arms differ on tryptophan and nothing else.**

> **Do not re-cut the arm thresholds to force a balanced split.** They were fixed in v3 and applied unchanged. Adjusting them post hoc violates the pre-registration and makes the result ineligible for the same statistical comparison.

### 8.2 Pre-registered analysis plan

| Outcome | Criterion |
|---|---|
| **CONFIRM** | highW median MIC ≥ 2 dilutions lower across the panel **AND** highW haemolysis materially worse |
| **REFUTE** | No MIC separation, or separation favouring lowW |
| **NULL** | MIC separates, haemolysis does not — tryptophan without the trade-off |

Primary analysis: Mann-Whitney on log2 MIC per organism. **No post-hoc arm redefinition.** With n = 4 in lowW, the two-arm comparison detects only very large effects — **the Trp-fraction regression across all 19 points is the analysis of record.**

### 8.3 External screening — four predictors, two excluded

| Predictor | lowW (4) | mid (5) | highW (10) | Status |
|---|---|---|---|---|
| AMP Scanner v2 = AMP | 1/4 | 4/5 | 9/10 | Informative, with a caveat |
| amPEPpy = AMP | 4/4 | 5/5 | 10/10 | **Non-discriminating** — pool was pre-filtered at ≥ 0.65 |
| HemoPI-2 = Non-Haemolytic | 4/4 | 4/5 | 4/10 | **Sole haemolysis evidence** |
| HLPpred-Fuse = Non-HLP | 4/4 | 3/5 | 9/10 | ❌ **EXCLUDED** — 47 % agreement with HemoPI-2 is chance; three runs on identical input returned counts of 10, 5 and 4 |

**Result 1 — the tryptophan–haemolysis relationship replicates.** Across all 19, peptides called haemolytic by HemoPI-2 have higher f_W: median 0.111 vs 0.056, **Mann-Whitney p = 0.0072**. v3 found the same direction on the continuous HC50 measure (U = 25, p = 0.0108). Two batches, two length regimes, two haemolysis measures, same direction.

> Report the **regression over all 19**, not the arm comparison — at n = 4, the two-arm Fisher exact test returns p = 0.0849 and **must not be presented as significant.**

**Result 2 — activity direction, with a live confound.** AMP Scanner v2 calls 1/4 lowW and 9/10 highW antimicrobial (Fisher p = 0.041). But if AMP Scanner is *itself* tryptophan-driven, it agrees with B2 because both read the same feature, not because both are right. One OLS of AMP Scanner probability on f_W would settle this — **not yet run.**

> ### 🚫 Do not filter this batch on all four predictors
> A four-predictor intersection yields 6 candidates. It uses an excluded tool, and — more seriously — filtering on HemoPI-2 "Non-Haemolytic" **removes high-tryptophan candidates, which is precisely the arm the design exists to compare.** It would void the pre-registered analysis and answer no question. **The 19-candidate batch as arranged is the experimental unit.**

---

## 9 · Gotchas that cost us weeks

*Every entry here is a real defect that shipped, ran, and produced numbers that looked fine.*

<table>
<tr><th width="30%">Gotcha</th><th>What happened, and the fix</th></tr>

<tr><td><b>🔴 Three-expert scoring</b><br><i>circular with the generator</i></td>
<td><code>score_candidates.py</code> contained <code>load_b2_with_lang_routed_out()</code>, which monkeypatched <code>PlexusGate.forward</code> to drop the LanguageExpert at inference — copied from the ablation script into the production scorer. With ESM-2 removed, the surviving experts read <b>the same physicochemical properties the generator maximises.</b><br><br>

| | 3-expert (as shipped) | 4-expert (corrected) |
|---|---|---|
| `amp_prob` range | 0.906 – 1.000 | 0.007 – 0.992 |
| `amp_prob` mean | ~0.99 | 0.755 |
| MC-dropout uncertainty | ~0.06 | **0.421** |

The uncertainty figure is the clearest diagnostic: the old pipeline was confident <b>not because the peptides were good, but because the component capable of disagreeing had been removed.</b><br><br>
<b>Fix:</b> <code>load_b2_full()</code>, with an assertion that the expert tuple has length 4.</td></tr>

<tr><td><b>🔴 amPEPpy silently disabled</b><br><i>false negatives presented as measurements</i></td>
<td><code>run_amp_pipeline.sh</code> hardcoded <code>--skip_ampep</code>. Across 40 run directories, <code>ampep_prob</code> was present but <b>entirely null</b>. Because <code>NaN >= threshold</code> evaluates <code>False</code> in pandas, <code>consensus_amp</code> was <code>False</code> for every row.<br><br>
Root cause of the tool failure: amPEPpy needs an explicit model path.<br>
<code>ampep predict -m amPEPpy/amPEP.model -t 20 -i in.fasta -o out.tsv</code><br><br>
<b>Fix:</b> flag removed; fatal guard in <code>rerank_candidates.py</code> aborts if the column is all-null.<br>
<b>Cost:</b> of a 52-peptide batch, <b>7 survived re-scoring.</b> Batch withdrawn.</td></tr>

<tr><td><b>🔴 Reranker never used the AMP score</b></td>
<td>The old formula was <code>(1 − hemo) × CPP × (1 − unc)</code> — it never touched <code>b2_amp_prob</code> and correlated with the <b>CPP head at r = 0.98</b>. Candidates were being ordered by predicted cell penetration.<br><br>
<b>Fix:</b> <code>rerank_score = (b2_amp_prob + ampep_prob) / 2</code>.</td></tr>

<tr><td><b>🟠 CD-HIT <code>-l</code> defaults to 10</b></td>
<td>It <b>silently discards every sequence at or below that length.</b> This removed 1,125 sequences from one corpus build — 930 of them short DBAASP peptides — before it was caught. CD-HIT reports success; the sequences are simply absent.<br><br>
<b>Fix:</b> every CD-HIT invocation now carries <code>-l 4</code> explicitly.</td></tr>

<tr><td><b>🟠 ESM-2 truncation at 62 residues</b></td>
<td>A cache bug corrupted embeddings for sequences longer than 62 aa and inflated early benchmarks. All results here are under full-length embeddings; pre-correction numbers are marked superseded in <code>RESULTS_FROZEN.md</code> and are <b>not comparable.</b></td></tr>

<tr><td><b>🟠 Haemolysis F1 = 0.0000 at AUROC 0.9643</b></td>
<td>The head trained unweighted at ~3.8 % prevalence (26:1 imbalance) because <code>pos_weight</code> was computed for the AMP head only. Unweighted BCE correctly learns to predict negative almost everywhere — the <i>ranking</i> was fine, but nothing ever crossed 0.5.<br><br>
<b>Fix:</b> threshold recalibration, not retraining. <b>0.50 → 0.140</b> (stable, 95 % CI [0.080, 0.290]). Test F1 0.0000 → 0.4622, MCC 0.0000 → 0.4940. Melittin correctly flips FAIL → PASS; reference sanity check reaches 5/5.</td></tr>

<tr><td><b>🟠 HemoPI-2 downgrades scikit-learn</b></td>
<td>It needs 1.3.1 and will silently downgrade the shared user-site that <code>amplexus</code> and amPEPpy depend on (1.3.2). <b>Quarantine it:</b> separate conda env, <code>PYTHONNOUSERSITE=1</code> pinned, invoked as <code>conda run -n hemopi2</code>.</td></tr>

<tr><td><b>🟠 Novelty is an artefact below 11 aa</b></td>
<td>The novelty reference contains <b>no sequences shorter than 11 residues</b>, so any generated candidate below 11 aa passes CD-HIT-2D novelty enforcement automatically — not because it is novel, but because there is nothing that short to match against. The v4 batch is 16–20 aa and unaffected. <b>Fix before any short-peptide run:</b> extend the reference, or set the generator minimum to 11.</td></tr>

<tr><td><b>🟡 Nine "silent artifact" incidents</b></td>
<td>Nine documented cases where <b>artifact existence did not establish artifact contents.</b> The standing rule: verify SHA-256 and contents, never file presence.</td></tr>

<tr><td><b>🟡 HydrAMP is a dead end — do not retry</b></td>
<td>Pins Keras 2.3.1 / TF 2.2, irreconcilable with the torch/transformers env; weights sit behind an interactive-OAuth DVC remote that cannot complete over SSH; its validated mode is analogue generation, which reinherits the unstable-parent problem; 25-residue cap. An env-name collision also silently installed it <i>into</i> the AMPlexus env. Recorded here specifically to prevent a retry.</td></tr>

<tr><td><b>🟡 <code>gate5_b3_train.py</code> inherited B2's paths</b></td>
<td>It would have overwritten the B2 checkpoint and metrics JSON on completion. Hence the <code>.LOCKED</code> suffix and <code>chmod 444</code> — the decision is encoded at the filesystem level, so substituting a checkpoint has to be deliberate.</td></tr>

</table>

---

## 10 · Known limitations

1. **Generation is rejection sampling, not learned generation.** Candidates come from a hand-specified biophysical region; diversity is bounded by the gates. Stated limitation, not an oversight.

2. **🔴 Neither classifier is informative inside the generator's own envelope.** Against random peptides matched to the generator's charge and µH envelope, amPEPpy separates the generation pool at **AUROC 0.4699** [0.4332, 0.5065] — indistinguishable from chance. The `b2_amp_prob` median gap is +0.041, and **48.4 % of random cationic amphipathic peptides clear the consensus gate.** Whatever selection value this pipeline delivers comes from the generator prior and the physicochemical gates, **not from the scoring model.** Better AMP-classifier training data would not change this.
   → *Direct consequence:* a batch of model-selected candidates **without random envelope-matched controls cannot distinguish model-selection value from biophysical-constraint value.* Adding 6–8 envelope-matched random peptides converts the batch into an interpretable experiment. **This decision is unresolved and blocks a defensible synthesis order.**

3. **Novel-stratum performance is below the pre-committed threshold.** Reported as a null result; no architectural iteration followed.

4. **The haemolytic head does not transfer** (0.96 internal → 0.61–0.71 external). Excluded from selection, reported as a covariate.

5. **Assay-panel structural mismatch.** The panel is 4 Gram-negative / 1 Gram-positive, while the generator produces cationic amphipathic α-helices — classically strongest against Gram-positive membranes and weakest against LPS-shielded, efflux-competent MDR Gram-negatives. Expected hit-rate order: *S. aureus* > *E. coli* > *P. aeruginosa* > *A. baumannii* ≈ *K. pneumoniae*. Documented, not solved.

6. **Padding masks are absent from mean pooling.** Known quiet issue, documented rather than fixed.

7. **Low statistical power in the arm design** (n = 4 in lowW). Use the continuous regression.

8. **Three-database sampling bias** in the AMP positive pool; effect on learned features uncharacterised.

9. **446 of B2's 7,073 training positives (6.3 %)** are absent from the 8,567 pool. Most likely peptides under 11 aa — **unconfirmed.**

---

## 11 · Reproducibility & artifact register

### 11.1 The three disciplines that keep this project honest

| Discipline | What it means in practice |
|---|---|
| **Append-only ledger** | All results, corrections and SHA-256 hashes go into `RESULTS_FROZEN.md` with dated amendments. **Never overwrite — always append with an amendment note.** |
| **Verification gates** | Every pipeline change is confirmed with a shape/output check before the next step. Artifact *existence* never establishes artifact *contents*. |
| **Pre-commits before code** | Kill criteria and design docs precede implementation. Path X was tested repeatedly and held. |

### 11.2 Artifact register

| Artifact | Path | Status |
|---|---|---|
| **Model of record** | `amplexus/checkpoints/best_model_b2.pt.LOCKED` | chmod 444, epoch 11 |
| Rejected alternates | `best_model_b3.pt`, `best_model_b3v2.pt` | Retained for future potency-regression work only |
| AMP positive pool | `AMP_positives/processed/all_amp_positives_dedup90.fasta` | 8,567, verified |
| Corpus provenance | `AMP_positives/processed/merge_amp_pool_report.txt` | Verified 2026-08-25 |
| ESM-2 frozen cache | `amplexus/data/esm2_residue_cache.pt` | 39,709 seqs · SHA-256 `fba84329…28a25630` |
| ESM-2 overlay cache | `amplexus/data/esm2_residue_cache_generated.pt` | 12,041 seqs |
| **Synthesis batch** | `results/amr_batch_v4_shortpool.csv` | 19 candidates, 26 columns |
| ⚠️ Superseded batch | `amr_batch_v4_shortpool_10cand_SUPERSEDED.csv` | **Do not use** |
| Unused six-DB pipeline | `New_AMP_positives/clean/` | 34,949 seqs; never trained B2 |
| Results ledger | `RESULTS_FROZEN.md` | Append-only |

> **Column note for v3 files.** `amr_batch_v3_twoarm.csv` carries **both** score sets: `b2_amp_prob` (three-expert, retained for audit) and `b2_amp_prob_f4` (four-expert). **Use the `_f4` columns.**

### 11.3 Environment of record

```
Host          Amigo — 80 cores, ~944 GB RAM, CPU-only, no GPU
Access        MobaXterm SSH
Env (main)    conda env `amplexus`, Python 3.8
Env (hemo)    conda env `hemopi2`, PYTHONNOUSERSITE=1  (sklearn conflict quarantine)
External      CD-HIT / CD-HIT-2D 4.7 · amPEPpy 1.1.0 (RF, OOB 0.834) · HemoPI-2 · AMP Scanner v2
Excluded      HLPpred-Fuse (irreproducible) · PeptiVerse (no programmatic interface)
```

---

## 12 · Roadmap & open items

**Blocking the synthesis order**
- [ ] 🔴 **Resolve the envelope-matched random controls decision (6–8 peptides).** The single largest scientific gap in the batch.

**Before manuscript submission**
- [ ] Re-derive envelope discrimination on the 5–20 aa pool — the published result is on v3's 21–30 aa envelope
- [ ] Regress AMP Scanner probability on f_W over the 19 candidates (one OLS) to settle independent corroboration vs correlated-predictor artefact
- [ ] Add HemoPI-2 **continuous** HC50 values — only the categorical call is present
- [ ] Run the stratified matched/novel Gabere benchmark for B2 specifically
- [ ] Confirm the 446 residual training positives
- [ ] Complete the provenance audit of `tiered_merged.csv` — trace all 19 back to source seed and length band
- [ ] Reconcile Appendix A discrepancies (split sizes, haemolysis class balance denominators)
- [ ] **Commit the pipeline to git** — `PROVENANCE.txt` currently records `no_git`

**Awaiting the bench**
- [ ] MIC assays across the five-organism panel · HC50 haemolysis assays

**Future**
- [ ] Fix the short-peptide novelty reference, or set the generator minimum to 11
- [ ] Resolve the status of `New_AMP_positives/` — wire it in deliberately or archive with a README
- [ ] Build the de novo *learned* generation component (currently deferred)
- [ ] Two-paper split under consideration: benchmark contamination · the LanguageExpert sign flip

---

## 13 · Citing & licence

### Citing

A methods manuscript is in preparation. Until it appears, please cite this repository and the model of record (`best_model_b2.pt.LOCKED`, epoch 11).

> **If you report AMPlexus numbers, carry the regime with them.** Quote matched and novel AUROC separately, and state whether the benchmark was decontaminated. A single headline AUROC on a contaminated benchmark is exactly the practice this project set out to document.

### Key references

1. Zhao J. *et al.* **deep-AMPpred.** *J. Chem. Inf. Model.* 2025, 65(2), 997–1008.
2. Zhang Y. *et al.* **PeptiVerse.** *bioRxiv* 2026. DOI: 10.64898/2025.12.31.697180
3. Ramos-Llorens M. *et al.* **PyAMPA.** *mSystems* 2024. DOI: 10.1128/msystems.01358-23
4. Ebrahimikondori H. *et al.* **tAMPer.** *Protein Science* 2024. DOI: 10.1002/pro.5076
5. Ma Y. *et al.* **DRAMP 4.0.** *Nucleic Acids Res.* 2025.
6. Pirtskhalava M. *et al.* **DBAASP v3.** *Nucleic Acids Res.* 2021.
7. Wang G. *et al.* **APD3.** *Nucleic Acids Res.* 2016.
8. Lawrence T.J. *et al.* **amPEPpy 1.0.** 2021.
9. Gabere M.N. & Noble W.S. **Empirical comparison of AMP prediction methods.** *Bioinformatics* 2017.
10. Murray C.J. *et al.* **Global burden of bacterial AMR in 2019.** *Lancet* 2022.

### Licence

**Code: MIT.** Training data is redistributed under the individual licences of each source database (DRAMP, DBAASP, APD6, CPPsite, Hemolytik, HemoPI, UniProt) — check each before redistributing derived corpora.

### Acknowledgements

Developed in the **Structural Biology & Bioinformatics Division, CSIR–Indian Institute of Chemical Biology, Kolkata**, under **Dr. Sucheta Tripathy**. Curation protocol and MIC-graded datasets contributed by **Aditya Upadhyay** (DOI 10.5281/zenodo.21704606) and **Meghashree Guha** . External haemolysis validation dataset contributed by **Meghashree Guha**.

---

<div align="center">

**AMPlexus** · research preview · candidates are in silico only until assayed

<sub>Model of record B2 locked under Path X · results ledger is append-only · verify hashes, not file presence</sub>

</div>
