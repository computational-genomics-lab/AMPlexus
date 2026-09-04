#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# setup_hemopi2_env.sh — actually isolate HemoPI2 from the shared user-site.
#
# The problem: ~/.local/lib/python3.8/site-packages is shared by every Python
# 3.8 conda env on this machine AND takes precedence over env site-packages.
# So `conda create` gave you a new prefix but not a new dependency set, and the
# sklearn downgrade hit the shared location — reverting amplexus/amPEPpy to
# 1.3.1 in the process.
#
# The fix, in two parts:
#   1. ~/.local stays on scikit-learn 1.3.2  -> amplexus + amPEPpy correct
#   2. hemopi2 env gets its own 1.3.1, and is ALWAYS invoked with
#      PYTHONNOUSERSITE=1 so it ignores ~/.local entirely
#
# amplexus is deliberately NOT modified. Do not set PYTHONNOUSERSITE on it.
#
#   bash setup_hemopi2_env.sh
# ---------------------------------------------------------------------------
set -euo pipefail

CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"

echo "=== 1/4  restore ~/.local to scikit-learn 1.3.2 (for amplexus + amPEPpy)"
conda activate amplexus
pip install --user --upgrade --force-reinstall 'scikit-learn==1.3.2' \
  2>&1 | tail -3
python3 -c "import sklearn;print('  amplexus sees sklearn', sklearn.__version__, sklearn.__file__)"
conda deactivate

echo
echo "=== 2/4  install HemoPI2 + sklearn 1.3.1 INTO the hemopi2 env"
conda activate hemopi2
export PYTHONNOUSERSITE=1
python -m pip install --no-cache-dir --ignore-installed \
  hemopi2 'scikit-learn==1.3.1' 2>&1 | tail -5

echo
echo "=== 3/4  pin PYTHONNOUSERSITE into the env so it is never forgotten"
conda env config vars set PYTHONNOUSERSITE=1 -n hemopi2
conda deactivate

echo
echo "=== 4/4  verify isolation"
echo "--- hemopi2 env:"
conda run -n hemopi2 python -c "
import sklearn, sys
print('   sklearn', sklearn.__version__)
print('   from   ', sklearn.__file__)
assert '.local' not in sklearn.__file__, 'STILL reading user-site — isolation failed'
assert sklearn.__version__ == '1.3.1', 'wrong version in hemopi2 env'
print('   isolation OK')
"
echo "--- amplexus env:"
conda run -n amplexus python3 -c "
import sklearn
print('   sklearn', sklearn.__version__)
print('   from   ', sklearn.__file__)
assert sklearn.__version__ == '1.3.2', 'amplexus not on 1.3.2'
print('   OK')
"

cat <<'EOF'

===========================================================================
DONE. From now on, call HemoPI2 like this — never from inside amplexus:

    conda run -n hemopi2 hemopi2 -i input.fa -o out.csv     # check real flags

In run_amp_pipeline.sh, replace any direct hemopi2 invocation with the
`conda run -n hemopi2 ...` form. amPEPpy and everything else stays in
amplexus, unchanged.

NEXT: re-verify amPEPpy is unaffected —
    conda activate amplexus
    PYTHONPATH=amplexus OMP_NUM_THREADS=40 python3 envelope_discrimination.py
Expect AUROC 0.4699 [0.4332, 0.5065] again. If it moved, the sklearn churn
changed amPEPpy's output and the envelope verdict needs re-deriving.
===========================================================================
EOF
