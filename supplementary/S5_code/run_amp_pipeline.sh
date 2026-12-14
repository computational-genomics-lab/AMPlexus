#!/usr/bin/env bash
#
# run_amp_pipeline.sh — standard reproducible AMR candidate pipeline
#
# One command: generate -> novelty-enforce -> extend cache -> score -> tier.
# Every run stamps seed + timestamp into the output dir so batches are
# recoverable. Cysteine handling: single-Cys REJECTED at generation
# (unusable for disulfide, oxidation-prone as free thiol). 0 or >=2 only.
#
# USAGE:
#   ./run_amp_pipeline.sh --batch_name run01 --seed 42 --n_target 10000
#
# All flags optional; defaults reproduce the reference run.
#
# REQUIRES (in the amplexus conda env):
#   - constrained_generator.py, score_candidates.py, rerank_candidates.py
#   - scripts/extend_cache_with_novel.py (append-aware cache extender)
#   - cd-hit-2d on PATH
#   - best_model_b2.pt.LOCKED, esm2_residue_cache.pt
#
set -euo pipefail

# ---- defaults --------------------------------------------------------------
BATCH_NAME="run_$(date +%Y%m%d_%H%M%S)"
SEED=42
N_TARGET=10000
TEMPERATURE=0.7
MIN_LEN=12
MAX_LEN=30
HEMO_MAX=0.50
CPP_MIN=0.50
UNC_MAX=0.35
DEVICE=cpu
THREADS=20  # sampler is thread-insensitive; 64 only for ESM-2
AUTO_EXTEND=0  # if 1, auto-embed missing sequences into the overlay cache on miss

PROJECT_ROOT="$HOME/AMP_peptide_testing_model"
TRAIN_FASTA="AMP_positives/processed/all_amp_positives_dedup90.fasta"
CHECKPOINT="amplexus/checkpoints/best_model_b2.pt.LOCKED"
CACHE="amplexus/data/esm2_residue_cache.pt"

# ---- parse args ------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --batch_name)  BATCH_NAME="$2"; shift 2 ;;
    --seed)        SEED="$2"; shift 2 ;;
    --n_target)    N_TARGET="$2"; shift 2 ;;
    --temperature) TEMPERATURE="$2"; shift 2 ;;
    --min_len)     MIN_LEN="$2"; shift 2 ;;
    --max_len)     MAX_LEN="$2"; shift 2 ;;
    --hemo_max)    HEMO_MAX="$2"; shift 2 ;;
    --cpp_min)     CPP_MIN="$2"; shift 2 ;;
    --unc_max)     UNC_MAX="$2"; shift 2 ;;
    --device)      DEVICE="$2"; shift 2 ;;
    --auto_extend_cache) AUTO_EXTEND=1; shift 1 ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^#//'; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

cd "$PROJECT_ROOT"
OUTDIR="${PROJECT_ROOT}/results/batches/${BATCH_NAME}"
mkdir -p "$OUTDIR"
touch "${OUTDIR}/.RUNNING"
trap 'rm -f "${OUTDIR}/.RUNNING"' EXIT

# ---- provenance stamp ------------------------------------------------------
GITHASH=$(git rev-parse --short HEAD 2>/dev/null || echo "no_git")
cat > "${OUTDIR}/PROVENANCE.txt" <<EOF
batch_name   : ${BATCH_NAME}
timestamp    : $(date -u +%Y-%m-%dT%H:%M:%SZ)
seed         : ${SEED}
n_target     : ${N_TARGET}
temperature  : ${TEMPERATURE}
min_len      : ${MIN_LEN}
max_len      : ${MAX_LEN}
hemo_max     : ${HEMO_MAX}
cpp_min      : ${CPP_MIN}
unc_max      : ${UNC_MAX}
git_hash     : ${GITHASH}
checkpoint   : ${CHECKPOINT}
train_fasta  : ${TRAIN_FASTA}
host         : $(hostname)
EOF
echo "[pipeline] provenance -> ${OUTDIR}/PROVENANCE.txt"
cat "${OUTDIR}/PROVENANCE.txt"

export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${THREADS}"

# ---- Stage 1: generate -----------------------------------------------------
echo "[pipeline] Stage 1: generate"
GEN_FASTA="${OUTDIR}/generated.fasta"
python3 pipeline/constrained_generator.py \
    --n_target "${N_TARGET}" \
    --out "${GEN_FASTA}" \
    --seed "${SEED}" \
    --temperature "${TEMPERATURE}" \
    --min_len "${MIN_LEN}" \
    --max_len "${MAX_LEN}" \
    --reject_single_cys      # <-- see note below; add this flag to generator

# ---- Stage 2+3: novelty + score (handles CD-HIT internally) ----------------
echo "[pipeline] Stage 2+3: novelty enforcement + scoring"
# score_candidates.py runs a preflight cache-coverage check and exits with
# code 2 (writing the missing sequences to <prefix>_cache_missing.fasta) if
# any novel survivors are absent from the frozen cache + overlay. On miss,
# if --auto_extend_cache was passed we embed the missing set into the OVERLAY
# cache (never into the frozen artifact) and retry. Otherwise we stop and
# tell the user how to extend manually.
#
# The overlay lives beside the frozen cache with the "_generated" suffix and
# is consulted automatically by amplexus.model.AMPlexus.embed_sequences.
OVERLAY_CACHE="${CACHE%.pt}_generated.pt"
MISS_FA="${OUTDIR}/scored_cache_missing.fasta"

run_score() {
  python3 pipeline/score_candidates.py \
      --candidates "${GEN_FASTA}" \
      --train_fasta "${TRAIN_FASTA}" \
      --checkpoint "${CHECKPOINT}" \
      --residue_cache "${CACHE}" \
      --out_prefix "${OUTDIR}/scored" \
      --cdhit_threads "${THREADS}" \
      --device "${DEVICE}"
}

# Use `if !` so `set -e` does not kill us on a non-zero exit; we want to
# inspect the exit code and decide whether to auto-extend.
if ! run_score; then
  if [[ -f "${MISS_FA}" && "${AUTO_EXTEND}" == "1" ]]; then
    N_MISS=$(grep -c '^>' "${MISS_FA}" || echo 0)
    echo "[pipeline] preflight reported ${N_MISS} missing sequences."
    echo "[pipeline] auto-extending OVERLAY cache: ${OVERLAY_CACHE}"
    echo "[pipeline] (this is the hour-scale ESM-2 embedding step)"
    # ASSUMPTION: extend_cache_with_novel.py accepts --input FASTA and --cache PATH
    # and appends by default. If your extender's flags differ (e.g. --fasta / --out)
    # adjust this ONE line. The frozen cache is never touched.
    python3 scripts/extend_cache_with_novel.py \
        --input "${MISS_FA}" \
        --cache "${OVERLAY_CACHE}"
    echo "[pipeline] retrying score with extended overlay..."
    run_score
  else
    echo "[pipeline] scoring failed."
    if [[ -f "${MISS_FA}" ]]; then
      echo "[pipeline] Cache miss detected. Missing sequences: ${MISS_FA}"
      echo "[pipeline] Re-run with --auto_extend_cache, or extend manually:"
      echo "  python3 scripts/extend_cache_with_novel.py \\"
      echo "      --input ${MISS_FA} \\"
      echo "      --cache ${OVERLAY_CACHE}"
    fi
    exit 1
  fi
fi

# ---- Stage 4: rerank + tier ------------------------------------------------
echo "[pipeline] Stage 4: rerank + cysteine tiering"
python3 pipeline/rerank_candidates.py \
    --scored "${OUTDIR}/scored_all_scored.csv" \
    --out "${OUTDIR}/reranked_top10.csv" \
    --out_pool "${OUTDIR}/strict_pool.csv" \
    --unc_max "${UNC_MAX}" \
    --amp_min 0.80 \
    --ampep_min 0.65 \
    --top_n 30

# tier by cysteine count (0=linear, >=2=cyclizable; single-Cys already rejected)
python3 - "${OUTDIR}/strict_pool.csv" "${OUTDIR}/tiered.csv" <<'PYEOF'
import sys, pandas as pd
inp, outp = sys.argv[1], sys.argv[2]
df = pd.read_csv(inp)
df['n_cys'] = df['sequence'].str.count('C')
df['tier'] = df['n_cys'].apply(lambda n: 'T1_linear' if n == 0 else 'T2_multiCys')
df = df.sort_values(['tier','charge','instability'], ascending=[True,False,True])
df.to_csv(outp, index=False)
print(df['tier'].value_counts().to_string())
print(f"saved -> {outp}")
PYEOF

echo "[pipeline] DONE. Outputs in ${OUTDIR}/"
echo "  generated.fasta       - raw biophysically-clean candidates"
echo "  scored_all_scored.csv - all novel candidates with B2 scores"
echo "  strict_pool.csv       - strict-band survivors"
echo "  tiered.csv            - final, cysteine-tiered synthesis list"
echo "  PROVENANCE.txt        - seed/timestamp/hash for reproducibility"
touch "${OUTDIR}/.COMPLETE"
